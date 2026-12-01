from __future__ import annotations

from dataclasses import dataclass, field
import json
import os
import re
import shutil
from typing import Dict, List, Optional, Set, Tuple

from ff_cvter.codegen.math_registry import DEFAULT_MATH_REGISTRY, MathRegistry
from ff_cvter.ir.nodes import (
    ArraySubscript,
    BinaryOp,
    BlockStmt,
    BreakStmt,
    CallExpr,
    CaseStmt,
    CastExpr,
    CompoundLiteralExpr,
    ContinueStmt,
    DefaultStmt,
    DoWhileStmt,
    Expr,
    ExprStmt,
    FloatLit,
    ForStmt,
    FunctionDef,
    GlobalVar,
    HeaderUnit,
    IfStmt,
    InitListExpr,
    IntLit,
    MemberAccess,
    ParamDef,
    ProjectIR,
    ReturnStmt,
    SimdLoopStmt,
    SizeofExpr,
    SourceLoc,
    Stmt,
    StructDef,
    SwitchStmt,
    TernaryOp,
    TranslationUnit,
    UnaryOp,
    has_nan_inf_guards,
    VarDeclStmt,
    VarRef,
    WhileStmt,
)
from ff_cvter.ir.types import CType, QFormat
from ff_cvter.passes.vectorize import VectorizeReport
from ff_cvter.quantizer.allocator import QuantPlan

_RUNTIME_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "runtime")
_RUNTIME_HEADERS = (
    "ff_fixed.h",
    "ff_math.h",
    "ff_simd.h",
    "ff_simd_scalar.h",
    "ff_simd_neon.h",
    "ff_simd_avx2.h",
)

_SKIP_INCLUDES = {'"math.h"', "<math.h>", '"float.h"', "<float.h>"}
_SAFE_ANGLE_INCLUDES = {
    "<stdint.h>",
    "<stddef.h>",
    "<stdbool.h>",
    "<string.h>",
    "<stdlib.h>",
    "<stdio.h>",
    "<limits.h>",
    "<inttypes.h>",
}
_LEN_PARAM_NAMES = ("n", "len", "length", "hop_len", "num_samples", "num_taps", "count", "size", "block_size", "frames")
_BAD_MACRO_RE = re.compile(r"\b(float|double|malloc|calloc|realloc|free)\b")


def _filter_fixed_macros(macros: List[str]) -> List[str]:
    return [m for m in macros if not _BAD_MACRO_RE.search(m)]


def _include_ok_in_fixed(inc: str) -> bool:
    if inc in _SKIP_INCLUDES:
        return False
    if inc.startswith('"'):
        return True
    return inc in _SAFE_ANGLE_INCLUDES


@dataclass
class EmitResult:
    out_dir: str
    c_files: List[str] = field(default_factory=list)
    h_files: List[str] = field(default_factory=list)
    bridge_c: str = ""
    bridge_redirect_h: str = ""
    manifest_path: str = ""


def _lit_qformat(val: float) -> QFormat:
    if val == 0.0:
        return QFormat(32, 30)
    return QFormat.from_peak(abs(val), bits=32, headroom_bits=1, safety_margin=1.1)


def _extract_literal_float(expr: Expr) -> Optional[float]:
    if isinstance(expr, FloatLit):
        return expr.value
    if isinstance(expr, IntLit):
        return float(expr.value)
    if isinstance(expr, UnaryOp) and expr.op == "-":
        inner = _extract_literal_float(expr.operand)
        return -inner if inner is not None else None
    if isinstance(expr, UnaryOp) and expr.op == "+":
        return _extract_literal_float(expr.operand)
    if isinstance(expr, CastExpr):
        return _extract_literal_float(expr.operand)
    return None


def _guard_name(filename: str) -> str:
    clean = re.sub(r"[^A-Za-z0-9]", "_", os.path.basename(filename)).upper()
    return f"FF_GEN_{clean}"


class FixedCEmitter:
    def __init__(
        self,
        project: ProjectIR,
        plan: QuantPlan,
        math_registry: Optional[MathRegistry] = None,
    ) -> None:
        self.project = project
        self.plan = plan
        self.math_registry = math_registry or DEFAULT_MATH_REGISTRY

    def _type_for_symbol(self, ctype: CType, symbol_id: str) -> str:
        if not ctype.is_float_like:
            return ctype.c_spelling()
        q = self.plan.get_format(symbol_id)
        const_prefix = "const " if ctype.is_const else ""
        stars = "*" * ctype.ptr_depth
        if stars:
            return f"{const_prefix}{q.c_type} {stars}"
        return f"{const_prefix}{q.c_type}"

    def _decl_for_symbol(self, ctype: CType, name: str, symbol_id: str) -> Tuple[str, Optional[QFormat]]:
        if not ctype.is_float_like:
            return ctype.c_spelling(name), None
        q = self.plan.get_format(symbol_id)
        const_prefix = "const " if ctype.is_const else ""
        stars = "*" * ctype.ptr_depth
        arr = f"[{ctype.array_size}]" if ctype.array_size is not None else ""
        if stars:
            return f"{const_prefix}{q.c_type} {stars}{name}{arr}", q
        return f"{const_prefix}{q.c_type} {name}{arr}", q

    def _convert_expr(self, code: str, src_q: Optional[QFormat], dst_q: QFormat) -> str:
        if src_q is None:
            return f"ff_convert_q{dst_q.bits}((int64_t)({code}), 0, {dst_q.frac})"
        if src_q.bits == dst_q.bits and src_q.frac == dst_q.frac:
            return code
        return f"ff_convert_q{dst_q.bits}((int64_t)({code}), {src_q.frac}, {dst_q.frac})"

    def _emit_struct_def(self, sdef: StructDef) -> List[str]:
        lines: List[str] = ["typedef struct {"]
        for fld in sdef.fields:
            decl, q = self._decl_for_symbol(fld.ctype, fld.name, fld.field_id)
            comment = f" /* {q} */" if q is not None else ""
            lines.append(f"    {decl};{comment}")
        tname = sdef.typedef_name or sdef.name
        lines.append(f"}} {tname};")
        return lines

    def _emit_fn_signature(self, fn: FunctionDef) -> str:
        prefix = "static " if fn.is_static else ""
        if fn.return_type.is_float_scalar:
            rq = self.plan.return_formats.get(fn.name, QFormat(32, 24))
            ret_str = rq.c_type
        else:
            ret_str = fn.return_type.c_spelling()

        p_parts: List[str] = []
        for p in fn.params:
            decl, q = self._decl_for_symbol(p.ctype, p.name, p.param_id)
            if q is not None:
                p_parts.append(f"{decl} /* {q} */")
            else:
                p_parts.append(decl)
        params_str = ", ".join(p_parts) if p_parts else "void"
        return f"{prefix}{ret_str} {fn.name}({params_str})"

    def emit_header(self, hpath: str, hu: HeaderUnit) -> str:
        guard = _guard_name(hpath)
        lines: List[str] = [
            f"#ifndef {guard}",
            f"#define {guard}",
            "",
            "#include <stdint.h>",
            '#include "ff_fixed.h"',
        ]
        for inc in hu.includes:
            if _include_ok_in_fixed(inc):
                lines.append(f"#include {inc}")
        safe_macros = _filter_fixed_macros(hu.macros)
        if safe_macros:
            lines.append("")
            lines.extend(safe_macros)
        lines.append("")

        # Structs defined in this header
        for sdef in self.project.structs.values():
            if os.path.realpath(sdef.loc.file) == os.path.realpath(hpath):
                lines.extend(self._emit_struct_def(sdef))
                lines.append("")

        # Pointer typedef aliases (e.g. typedef sf_snd_st *sf_snd;)
        for alias_name, alias_ct in hu.pointer_typedefs:
            lines.append(f"typedef {alias_ct.c_spelling(alias_name)};")
        if hu.pointer_typedefs:
            lines.append("")

        # Function prototypes declared in this header (skip internal static helpers)
        for fn in self.project.functions.values():
            if not fn.is_static and any(os.path.realpath(d) == os.path.realpath(hpath) for d in fn.declared_in):
                lines.append(f"{self._emit_fn_signature(fn)};")
        lines.append("")
        lines.append(f"#endif /* {guard} */")
        return "\n".join(lines) + "\n"

    def emit_tu(self, tu: TranslationUnit) -> str:
        lines: List[str] = []
        if has_nan_inf_guards(self.project):
            lines.append("#define FF_PROPAGATE_INF 1")
        lines.extend([
            "#include <stdint.h>",
            '#include "ff_fixed.h"',
            '#include "ff_math.h"',
            '#include "ff_simd.h"',
        ])
        for inc in tu.includes:
            if _include_ok_in_fixed(inc):
                lines.append(f"#include {inc}")
        safe_macros = _filter_fixed_macros(tu.macros)
        if safe_macros:
            lines.append("")
            lines.extend(safe_macros)
        lines.append("")

        # Structs defined directly in this .c file
        for sdef in self.project.structs.values():
            if os.path.realpath(sdef.defined_in) == os.path.realpath(tu.path):
                lines.extend(self._emit_struct_def(sdef))
                lines.append("")

        # Globals
        for gname in tu.globals:
            g = self.project.globals[gname]
            lines.append(self._emit_global(g))
        if tu.globals:
            lines.append("")

        # Forward declarations for all functions defined in this TU
        has_fn_defs = False
        for fname in tu.functions:
            fn = self.project.functions[fname]
            if fn.body is not None:
                lines.append(f"{self._emit_fn_signature(fn)};")
                has_fn_defs = True
        if has_fn_defs:
            lines.append("")

        # Functions
        for fname in tu.functions:
            fn = self.project.functions[fname]
            if fn.body is not None:
                lines.extend(self._emit_function(fn))
                lines.append("")

        return "\n".join(lines)

    def _emit_global(self, g: GlobalVar) -> str:
        prefix = "static " if g.is_static else ""
        decl, q = self._decl_for_symbol(g.ctype, g.name, g.var_id)
        comment = f" /* {q} */" if q is not None else ""
        if g.init is None:
            return f"{prefix}{decl};{comment}"
        if q is not None and g.ctype.ptr_depth == 0:
            if isinstance(g.init, InitListExpr):
                elems = []
                for el in g.init.elements:
                    fval = _extract_literal_float(el)
                    if fval is not None:
                        elems.append(str(q.quantize(fval)))
                    else:
                        ec, eq = self._emit_expr(el, preferred_q=q)
                        elems.append(self._convert_expr(ec, eq, q))
                init_str = "{ " + ", ".join(elems) + " }"
            else:
                fval = _extract_literal_float(g.init)
                if fval is not None:
                    init_str = str(q.quantize(fval))
                else:
                    ic, iq = self._emit_expr(g.init, preferred_q=q)
                    init_str = self._convert_expr(ic, iq, q)
            return f"{prefix}{decl} = {init_str};{comment}"
        ic, _ = self._emit_expr(g.init)
        return f"{prefix}{decl} = {ic};"

    def _emit_function(self, fn: FunctionDef) -> List[str]:
        sig = self._emit_fn_signature(fn)
        lines: List[str] = [f"{sig} {{"]
        if fn.body is not None:
            for st in fn.body.stmts:
                lines.extend(self._emit_stmt(fn, st, indent=1))
        lines.append("}")
        return lines

    def _emit_stmt(self, fn: FunctionDef, stmt: Stmt, indent: int) -> List[str]:
        pad = "    " * indent
        if isinstance(stmt, BlockStmt):
            out = [f"{pad}{{"]
            for s in stmt.stmts:
                out.extend(self._emit_stmt(fn, s, indent + 1))
            out.append(f"{pad}}}")
            return out

        if isinstance(stmt, VarDeclStmt):
            decl, q = self._decl_for_symbol(stmt.ctype, stmt.name, stmt.var_id)
            comment = f" /* {q} */" if q is not None else ""
            if stmt.init is None:
                return [f"{pad}{decl};{comment}"]
            if q is not None and stmt.ctype.ptr_depth == 0:
                if isinstance(stmt.init, InitListExpr):
                    elems = []
                    for el in stmt.init.elements:
                        fval = _extract_literal_float(el)
                        if fval is not None:
                            elems.append(str(q.quantize(fval)))
                        else:
                            ec, eq = self._emit_expr(el, preferred_q=q)
                            elems.append(self._convert_expr(ec, eq, q))
                    init_str = "{ " + ", ".join(elems) + " }"
                    return [f"{pad}{decl} = {init_str};{comment}"]
                fval = _extract_literal_float(stmt.init)
                if fval is not None:
                    qval = q.quantize(fval)
                    lit_s = f"{qval}LL" if q.bits == 64 else str(qval)
                    return [f"{pad}{decl} = {lit_s};{comment}"]
                ic, iq = self._emit_expr(stmt.init, preferred_q=q)
                conv = self._convert_expr(ic, iq, q)
                return [f"{pad}{decl} = {conv};{comment}"]
            ic, _ = self._emit_expr(stmt.init)
            return [f"{pad}{decl} = {ic};"]

        if isinstance(stmt, ExprStmt):
            ec, _ = self._emit_expr(stmt.expr)
            return [f"{pad}{ec};"]

        if isinstance(stmt, IfStmt):
            cond_s, _ = self._emit_expr(stmt.cond)
            out = [f"{pad}if ({cond_s}) {{"]
            out.extend(self._emit_stmt_body(fn, stmt.then_branch, indent + 1))
            if stmt.else_branch is not None:
                out.append(f"{pad}}} else {{")
                out.extend(self._emit_stmt_body(fn, stmt.else_branch, indent + 1))
            out.append(f"{pad}}}")
            return out

        if isinstance(stmt, ForStmt):
            init_s = ""
            if stmt.init is not None:
                if isinstance(stmt.init, VarDeclStmt):
                    decl, q = self._decl_for_symbol(stmt.init.ctype, stmt.init.name, stmt.init.var_id)
                    if stmt.init.init is not None:
                        ic, iq = self._emit_expr(stmt.init.init, preferred_q=q)
                        rhs = self._convert_expr(ic, iq, q) if q is not None else ic
                        init_s = f"{decl} = {rhs}"
                    else:
                        init_s = decl
                elif isinstance(stmt.init, ExprStmt):
                    init_s, _ = self._emit_expr(stmt.init.expr)
            cond_s = self._emit_expr(stmt.cond)[0] if stmt.cond is not None else ""
            inc_s = self._emit_expr(stmt.inc)[0] if stmt.inc is not None else ""
            out = [f"{pad}for ({init_s}; {cond_s}; {inc_s}) {{"]
            out.extend(self._emit_stmt_body(fn, stmt.body, indent + 1))
            out.append(f"{pad}}}")
            return out

        if isinstance(stmt, WhileStmt):
            cond_s, _ = self._emit_expr(stmt.cond)
            out = [f"{pad}while ({cond_s}) {{"]
            out.extend(self._emit_stmt_body(fn, stmt.body, indent + 1))
            out.append(f"{pad}}}")
            return out

        if isinstance(stmt, DoWhileStmt):
            cond_s, _ = self._emit_expr(stmt.cond)
            out = [f"{pad}do {{"]
            out.extend(self._emit_stmt_body(fn, stmt.body, indent + 1))
            out.append(f"{pad}}} while ({cond_s});")
            return out

        if isinstance(stmt, SwitchStmt):
            cond_s, _ = self._emit_expr(stmt.cond)
            out = [f"{pad}switch ({cond_s}) {{"]
            out.extend(self._emit_stmt_body(fn, stmt.body, indent + 1))
            out.append(f"{pad}}}")
            return out

        if isinstance(stmt, CaseStmt):
            val_s, _ = self._emit_expr(stmt.value)
            out = [f"{pad}case {val_s}:"]
            out.extend(self._emit_stmt(fn, stmt.body, indent + 1))
            return out

        if isinstance(stmt, DefaultStmt):
            out = [f"{pad}default:"]
            out.extend(self._emit_stmt(fn, stmt.body, indent + 1))
            return out

        if isinstance(stmt, ReturnStmt):
            if stmt.value is None:
                return [f"{pad}return;"]
            if fn.return_type.is_float_scalar:
                rq = self.plan.return_formats.get(fn.name, QFormat(32, 24))
                vc, vq = self._emit_expr(stmt.value, preferred_q=rq)
                return [f"{pad}return {self._convert_expr(vc, vq, rq)};"]
            vc, _ = self._emit_expr(stmt.value)
            return [f"{pad}return {vc};"]

        if isinstance(stmt, BreakStmt):
            return [f"{pad}break;"]
        if isinstance(stmt, ContinueStmt):
            return [f"{pad}continue;"]

        if isinstance(stmt, SimdLoopStmt):
            return self._emit_simd_stmt(stmt, indent)

        raise TypeError(f"Unsupported stmt in C emitter: {type(stmt)}")

    def _emit_stmt_body(self, fn: FunctionDef, stmt: Stmt, indent: int) -> List[str]:
        if isinstance(stmt, BlockStmt):
            out: List[str] = []
            for s in stmt.stmts:
                out.extend(self._emit_stmt(fn, s, indent))
            return out
        return self._emit_stmt(fn, stmt, indent)

    def _emit_simd_stmt(self, s: SimdLoopStmt, indent: int) -> List[str]:
        pad = "    " * indent
        cnt, _ = self._emit_expr(s.count_expr)
        pat = s.pattern

        if pat in ("dot", "dot_rev"):
            assert s.a_q and s.b_q and s.acc_var and s.acc_q and s.in_a and s.in_b
            bits = s.a_q.bits
            pa, _ = self._emit_expr(s.in_a)
            pb, _ = self._emit_expr(s.in_b)
            acc_name = s.acc_var.name
            prod_frac = s.a_q.frac + s.b_q.frac
            acc_bits = s.acc_q.bits
            if bits == 32 and prod_frac > 48:
                rshift = prod_frac - 48
                fn_name = f"ff_simd_{pat}_scaled_q32"
                simd_call = f"{fn_name}({pa}, {pb}, (int)({cnt}), {rshift})"
                effective_frac = 48
            else:
                fn_name = f"ff_simd_{pat}_q{bits}"
                simd_call = f"{fn_name}({pa}, {pb}, (int)({cnt}))"
                effective_frac = prod_frac
            return [
                f"{pad}/* SIMD vectorized {pat} ({bits}-bit) */",
                f"{pad}{{",
                f"{pad}    int64_t _ff_simd_acc = {simd_call};",
                f"{pad}    {acc_name} = ff_add_q{acc_bits}((int64_t){acc_name}, {s.acc_q.frac}, _ff_simd_acc, {effective_frac}, {s.acc_q.frac});",
                f"{pad}}}",
            ]

        if pat in ("vscale", "vaxpy"):
            assert s.out_q and s.a_q and s.out_buf and s.in_a and s.scalar_gain
            bits = s.out_q.bits
            pout, _ = self._emit_expr(s.out_buf)
            pin, _ = self._emit_expr(s.in_a)
            # Represent gain in target bit-width
            gain_target_q = QFormat(bits, min(bits - 2, (s.gain_q or s.a_q).frac))
            fval = _extract_literal_float(s.scalar_gain)
            if fval is not None:
                gain_target_q = QFormat.from_peak(abs(fval), bits=bits, headroom_bits=1, safety_margin=1.1)
                gain_code = str(gain_target_q.quantize(fval))
            else:
                gc, gq = self._emit_expr(s.scalar_gain, preferred_q=gain_target_q)
                gain_code = self._convert_expr(gc, gq, gain_target_q)
            shift = s.a_q.frac + gain_target_q.frac - s.out_q.frac
            fn_name = f"ff_simd_{pat}_q{bits}"
            return [
                f"{pad}/* SIMD vectorized {pat} ({bits}-bit) */",
                f"{pad}{fn_name}({pout}, {pin}, ({gain_target_q.c_type})({gain_code}), {shift}, (int)({cnt}));",
            ]

        if pat in ("vadd", "vsub", "vmul"):
            assert s.out_q and s.a_q and s.b_q and s.out_buf and s.in_a and s.in_b
            bits = s.out_q.bits
            pout, _ = self._emit_expr(s.out_buf)
            pa, _ = self._emit_expr(s.in_a)
            pb, _ = self._emit_expr(s.in_b)
            fn_name = f"ff_simd_{pat}_q{bits}"
            if pat == "vmul":
                shift = s.a_q.frac + s.b_q.frac - s.out_q.frac
                return [
                    f"{pad}/* SIMD vectorized vmul ({bits}-bit) */",
                    f"{pad}{fn_name}({pout}, {pa}, {pb}, {shift}, (int)({cnt}));",
                ]
            return [
                f"{pad}/* SIMD vectorized {pat} ({bits}-bit) */",
                f"{pad}{fn_name}({pout}, {pa}, {pb}, {s.a_q.frac}, {s.b_q.frac}, {s.out_q.frac}, (int)({cnt}));",
            ]

        if pat == "vclamp":
            assert s.out_q and s.a_q and s.out_buf and s.in_a and s.clamp_lo and s.clamp_hi
            bits = s.out_q.bits
            pout, _ = self._emit_expr(s.out_buf)
            pin, _ = self._emit_expr(s.in_a)
            # Note: clamp bounds converted to out_q
            lo_f = _extract_literal_float(s.clamp_lo)
            hi_f = _extract_literal_float(s.clamp_hi)
            if lo_f is not None:
                lo_code = str(s.out_q.quantize(lo_f))
            else:
                lc, lq = self._emit_expr(s.clamp_lo, preferred_q=s.out_q)
                lo_code = self._convert_expr(lc, lq, s.out_q)
            if hi_f is not None:
                hi_code = str(s.out_q.quantize(hi_f))
            else:
                hc, hq = self._emit_expr(s.clamp_hi, preferred_q=s.out_q)
                hi_code = self._convert_expr(hc, hq, s.out_q)
            # If input frac differs from out frac, align first via vscale(gain=1) or scalar loop;
            # when unified in audio-mixed/q31/q15 they share the same QFormat.
            lines = [f"{pad}/* SIMD vectorized vclamp ({bits}-bit) */"]
            if s.a_q.frac != s.out_q.frac:
                lines.append(
                    f"{pad}for (int _ff_i = 0; _ff_i < (int)({cnt}); _ff_i++) "
                    f"{{ {pout}[_ff_i] = ff_convert_q{bits}({pin}[_ff_i], {s.a_q.frac}, {s.out_q.frac}); }}"
                )
                pin = pout
            lines.append(
                f"{pad}ff_simd_vclamp_q{bits}({pout}, {pin}, ({s.out_q.c_type})({lo_code}), ({s.out_q.c_type})({hi_code}), (int)({cnt}));"
            )
            return lines

        if pat == "butterfly":
            assert s.in_a and s.im_a and s.in_b and s.im_b and s.tw_re and s.tw_im and s.tw_q
            r1, _ = self._emit_expr(s.in_a)
            i1, _ = self._emit_expr(s.im_a)
            r2, _ = self._emit_expr(s.in_b)
            i2, _ = self._emit_expr(s.im_b)
            wre, _ = self._emit_expr(s.tw_re)
            wim, _ = self._emit_expr(s.tw_im)
            fn_name = "ff_simd_butterfly_q32_tw16" if s.tw_q.bits == 16 else "ff_simd_butterfly_q32"
            return [
                f"{pad}/* SIMD vectorized Radix-2 butterfly (32-bit data, {s.tw_q.bits}-bit twiddles) */",
                f"{pad}{fn_name}({r1}, {i1}, {r2}, {i2}, {wre}, {wim}, {s.tw_q.frac}, (int)({cnt}));",
            ]

        raise ValueError(f"Unknown SIMD pattern: {pat}")

    def _emit_lvalue(self, expr: Expr) -> Tuple[str, Optional[QFormat]]:
        if isinstance(expr, VarRef):
            q = self.plan.get_format(expr.target_id) if expr.ctype.is_float_scalar else None
            return expr.name, q
        if isinstance(expr, MemberAccess):
            op = "->" if expr.is_arrow else "."
            base_c, _ = self._emit_expr(expr.base)
            q = self.plan.get_format(expr.target_id) if expr.ctype.is_float_scalar else None
            return f"{base_c}{op}{expr.member}", q
        if isinstance(expr, ArraySubscript):
            base_c, _ = self._emit_expr(expr.base)
            idx_c, _ = self._emit_expr(expr.index)
            q = self._resolve_array_q(expr.base) if expr.ctype.is_float_scalar else None
            return f"{base_c}[{idx_c}]", q
        if isinstance(expr, UnaryOp) and expr.op == "*":
            op_c, _ = self._emit_expr(expr.operand)
            q = self._resolve_array_q(expr.operand) if expr.ctype.is_float_scalar else None
            return f"(*{op_c})", q
        return self._emit_expr(expr)

    def _resolve_array_q(self, expr: Expr) -> QFormat:
        if isinstance(expr, CastExpr):
            return self._resolve_array_q(expr.operand)
        if isinstance(expr, VarRef):
            return self.plan.get_format(expr.target_id)
        if isinstance(expr, MemberAccess):
            return self.plan.get_format(expr.target_id)
        if isinstance(expr, ArraySubscript):
            return self._resolve_array_q(expr.base)
        if isinstance(expr, UnaryOp) and expr.op in ("++", "--", "&", "*"):
            return self._resolve_array_q(expr.operand)
        if isinstance(expr, BinaryOp) and expr.op in ("+", "-"):
            if expr.lhs.ctype.is_float_ptr:
                return self._resolve_array_q(expr.lhs)
            if expr.rhs.ctype.is_float_ptr:
                return self._resolve_array_q(expr.rhs)
        return self.plan.get_format(expr.node_id)

    def _emit_expr(self, expr: Expr, preferred_q: Optional[QFormat] = None) -> Tuple[str, Optional[QFormat]]:
        if isinstance(expr, FloatLit):
            q = preferred_q or _lit_qformat(expr.value)
            val = q.quantize(expr.value)
            lit_s = f"{val}LL" if q.bits == 64 else str(val)
            return lit_s, q

        if isinstance(expr, IntLit):
            return str(expr.value), None

        if isinstance(expr, VarRef):
            if expr.ctype.is_float_scalar:
                return expr.name, self.plan.get_format(expr.target_id)
            return expr.name, None

        if isinstance(expr, MemberAccess):
            base_c, _ = self._emit_expr(expr.base)
            op = "->" if expr.is_arrow else "."
            code = f"{base_c}{op}{expr.member}"
            if expr.ctype.is_float_scalar:
                return code, self.plan.get_format(expr.target_id)
            return code, None

        if isinstance(expr, ArraySubscript):
            base_c, _ = self._emit_expr(expr.base)
            idx_c, _ = self._emit_expr(expr.index)
            code = f"{base_c}[{idx_c}]"
            if expr.ctype.is_float_scalar:
                return code, self._resolve_array_q(expr.base)
            return code, None

        if isinstance(expr, CastExpr):
            # Cast from int -> float: preserve exact integer value as Q64.0
            if expr.ctype.is_float_scalar and not expr.operand.ctype.is_float_like:
                oc, oq = self._emit_expr(expr.operand)
                if oq is None:
                    return f"((int64_t)({oc}))", QFormat(64, 0)
            # Cast from float -> int: arithmetic round-shift by frac
            if not expr.ctype.is_float_like and expr.operand.ctype.is_float_scalar:
                oc, oq = self._emit_expr(expr.operand)
                if oq is not None:
                    return f"(({expr.ctype.c_spelling()})ff_rshift_round64((int64_t)({oc}), {oq.frac}))", None
            oc, oq = self._emit_expr(expr.operand, preferred_q=preferred_q)
            if expr.is_implicit or expr.ctype.is_float_like:
                return oc, oq
            return f"(({expr.ctype.c_spelling()})({oc}))", None

        if isinstance(expr, UnaryOp):
            if expr.op in ("++", "--"):
                lc, _ = self._emit_lvalue(expr.operand)
                return (f"{lc}{expr.op}" if expr.is_postfix else f"{expr.op}{lc}"), None
            if expr.op == "&":
                lc, _ = self._emit_lvalue(expr.operand)
                return f"(&{lc})", None
            if expr.op == "*":
                oc, _ = self._emit_expr(expr.operand)
                if expr.ctype.is_float_scalar:
                    return f"(*{oc})", self._resolve_array_q(expr.operand)
                return f"(*{oc})", None

            oc, oq = self._emit_expr(expr.operand, preferred_q=preferred_q)
            if expr.op == "-" and oq is not None:
                return f"ff_neg_q{oq.bits}({oc})", oq
            if expr.op == "+" and oq is not None:
                return oc, oq
            return f"({expr.op}({oc}))", None

        if isinstance(expr, BinaryOp):
            return self._emit_binary_op(expr, preferred_q)

        if isinstance(expr, TernaryOp):
            if expr.ctype.is_float_scalar:
                cond_c, _ = self._emit_expr(expr.cond)
                out_q = preferred_q or self.plan.get_format(expr.node_id)
                tc, tq = self._emit_expr(expr.then_expr, preferred_q=out_q)
                ec, eq = self._emit_expr(expr.else_expr, preferred_q=out_q)
                tc_conv = self._convert_expr(tc, tq, out_q)
                ec_conv = self._convert_expr(ec, eq, out_q)
                return f"(({cond_c}) ? ({tc_conv}) : ({ec_conv}))", out_q
            tc, _ = self._emit_expr(expr.then_expr)
            ec, _ = self._emit_expr(expr.else_expr)
            if tc == ec:
                return tc, None
            cond_c, _ = self._emit_expr(expr.cond)
            return f"(({cond_c}) ? ({tc}) : ({ec}))", None

        if isinstance(expr, CallExpr):
            if self.math_registry.supports(expr.callee):
                out_q = preferred_q or self.plan.get_format(expr.node_id)
                arg_pairs: List[Tuple[str, QFormat]] = []
                for arg in expr.args:
                    fval = _extract_literal_float(arg)
                    if fval is not None:
                        aq = _lit_qformat(fval)
                        ac = str(aq.quantize(fval))
                    else:
                        ac, aq_opt = self._emit_expr(arg)
                        aq = aq_opt or QFormat(32, 0)
                    arg_pairs.append((ac, aq))
                code = self.math_registry.emit(expr.callee, arg_pairs, out_q)
                if not expr.ctype.is_float_scalar:
                    return code, None
                return code, out_q

            callee_fn = self.project.functions.get(expr.callee)
            arg_strs: List[str] = []
            for idx, arg in enumerate(expr.args):
                target_q: Optional[QFormat] = None
                if callee_fn and idx < len(callee_fn.params) and callee_fn.params[idx].ctype.is_float_scalar:
                    target_q = self.plan.get_format(callee_fn.params[idx].param_id)
                ac, aq = self._emit_expr(arg, preferred_q=target_q)
                if target_q is not None:
                    arg_strs.append(self._convert_expr(ac, aq, target_q))
                else:
                    arg_strs.append(ac)
            call_code = f"{expr.callee}({', '.join(arg_strs)})"
            if expr.ctype.is_float_scalar:
                ret_q = self.plan.return_formats.get(expr.callee, self.plan.get_format(expr.node_id))
                return call_code, ret_q
            return call_code, None

        if isinstance(expr, InitListExpr):
            elems = [self._emit_expr(e, preferred_q=preferred_q)[0] for e in expr.elements]
            return "{" + ", ".join(elems) + "}", None

        if isinstance(expr, CompoundLiteralExpr):
            sdef = self.project.structs.get(expr.ctype.struct_name or "")
            parts: List[str] = []
            for idx, el in enumerate(expr.elements):
                if sdef and idx < len(sdef.fields):
                    fld = sdef.fields[idx]
                    if fld.ctype.is_float_scalar:
                        fq = self.plan.get_format(fld.field_id)
                        fval = _extract_literal_float(el)
                        if fval is not None:
                            qval = fq.quantize(fval)
                            parts.append(f"{qval}LL" if fq.bits == 64 else str(qval))
                        else:
                            ec, eq = self._emit_expr(el, preferred_q=fq)
                            parts.append(self._convert_expr(ec, eq, fq))
                        continue
                ec, _ = self._emit_expr(el)
                parts.append(ec)
            tname = expr.ctype.c_spelling()
            return f"({tname}){{ {', '.join(parts)} }}", None

        if isinstance(expr, SizeofExpr):
            if expr.arg_type is not None:
                return f"sizeof({expr.arg_type.c_spelling()})", None
            if expr.arg_expr is not None:
                ec, _ = self._emit_expr(expr.arg_expr)
                return f"sizeof({ec})", None
            return "sizeof(int)", None

        raise TypeError(f"Unsupported expr in C emitter: {type(expr)}")

    def _emit_binary_op(self, expr: BinaryOp, preferred_q: Optional[QFormat]) -> Tuple[str, Optional[QFormat]]:
        op = expr.op

        # Assignments
        if op == "=":
            lc, lq = self._emit_lvalue(expr.lhs)
            if lq is not None:
                fval = _extract_literal_float(expr.rhs)
                if fval is not None:
                    qval = lq.quantize(fval)
                    lit_s = f"{qval}LL" if lq.bits == 64 else str(qval)
                    return f"({lc} = {lit_s})", lq
                rc, rq = self._emit_expr(expr.rhs, preferred_q=lq)
                return f"({lc} = {self._convert_expr(rc, rq, lq)})", lq
            rc, _ = self._emit_expr(expr.rhs)
            return f"({lc} = {rc})", None

        if op in ("+=", "-=", "*=", "/=", "<<=", ">>=", "&=", "|=", "^="):
            lc, lq = self._emit_lvalue(expr.lhs)
            if lq is not None and op in ("+=", "-=", "*=", "/="):
                fn_map = {"+=": "ff_add", "-=": "ff_sub", "*=": "ff_mul", "/=": "ff_div"}
                rc, rq = self._emit_expr(expr.rhs, preferred_q=lq)
                r_frac = rq.frac if rq is not None else 0
                fn = f"{fn_map[op]}_q{lq.bits}"
                return f"({lc} = {fn}((int64_t)({lc}), {lq.frac}, (int64_t)({rc}), {r_frac}, {lq.frac}))", lq
            rc, _ = self._emit_expr(expr.rhs)
            return f"({lc} {op} {rc})", None

        # Comparisons
        if op in ("<", "<=", ">", ">=", "==", "!="):
            if expr.lhs.ctype.is_float_scalar or expr.rhs.ctype.is_float_scalar:
                # Choose preferred Q for any literal on the other side
                lc, lq = self._emit_expr(expr.lhs)
                rc, rq = self._emit_expr(expr.rhs, preferred_q=lq)
                if lq is None and rq is not None:
                    lc, lq = self._emit_expr(expr.lhs, preferred_q=rq)
                lf = lq.frac if lq is not None else 0
                rf = rq.frac if rq is not None else 0
                return f"(ff_cmp_q((int64_t)({lc}), {lf}, (int64_t)({rc}), {rf}) {op} 0)", None
            lc, _ = self._emit_expr(expr.lhs)
            rc, _ = self._emit_expr(expr.rhs)
            return f"({lc} {op} {rc})", None

        # Fixed-point arithmetic
        if op in ("+", "-", "*", "/") and expr.ctype.is_float_scalar:
            out_q = (
                self.plan.formats[expr.node_id]
                if expr.node_id in self.plan.formats
                else (preferred_q or self.plan.get_format(expr.node_id))
            )
            lc, lq = self._emit_expr(expr.lhs)
            rc, rq = self._emit_expr(expr.rhs)
            lf = lq.frac if lq is not None else 0
            rf = rq.frac if rq is not None else 0
            fn_map = {"+": "ff_add", "-": "ff_sub", "*": "ff_mul", "/": "ff_div"}
            fn = f"{fn_map[op]}_q{out_q.bits}"
            return f"{fn}((int64_t)({lc}), {lf}, (int64_t)({rc}), {rf}, {out_q.frac})", out_q

        # Integer / logical ops
        lc, _ = self._emit_expr(expr.lhs)
        rc, _ = self._emit_expr(expr.rhs)
        return f"({lc} {op} {rc})", None


class BridgeEmitter:
    """Emits ff_bridge.c and ff_bridge_redirect.h so an unmodified float driver can verify fixed-point code."""

    def __init__(self, project: ProjectIR, plan: QuantPlan) -> None:
        self.project = project
        self.plan = plan

    def _exported_functions(self) -> List[FunctionDef]:
        return [
            fn
            for fn in self.project.functions.values()
            if fn.body is not None
            and not fn.is_static
            and not any(p.ctype.ptr_depth >= 2 for p in fn.params)
        ]

    def emit_redirect_header(self) -> str:
        lines = [
            "#ifndef FF_BRIDGE_REDIRECT_H",
            "#define FF_BRIDGE_REDIRECT_H",
            "",
        ]
        for fn in self._exported_functions():
            lines.append(f"#define {fn.name} ff_bridge_{fn.name}")
        lines.append("")
        lines.append("#endif /* FF_BRIDGE_REDIRECT_H */")
        return "\n".join(lines) + "\n"

    def emit_bridge_c(self) -> str:
        lines: List[str] = [
            "#define FF_OVERFLOW_STORAGE 1",
            '#include "ff_fixed.h"',
        ]
        for hpath in self.project.headers:
            lines.append(f'#include "{os.path.basename(hpath)}"')
        lines.extend(
            [
                "#include <stdio.h>",
                "#include <stdlib.h>",
                "#include <string.h>",
                "",
                "static int64_t *g_ff_bridge_raw = NULL;",
                "static double *g_ff_bridge_flt = NULL;",
                "static size_t g_ff_bridge_raw_len = 0;",
                "static size_t g_ff_bridge_raw_cap = 0;",
                "",
                "static void ff_bridge_log_val(int64_t raw, double flt) {",
                "    if (g_ff_bridge_raw_len >= g_ff_bridge_raw_cap) {",
                "        g_ff_bridge_raw_cap = g_ff_bridge_raw_cap ? g_ff_bridge_raw_cap * 2 : 1024;",
                "        g_ff_bridge_raw = (int64_t *)realloc(g_ff_bridge_raw, g_ff_bridge_raw_cap * sizeof(int64_t));",
                "        g_ff_bridge_flt = (double *)realloc(g_ff_bridge_flt, g_ff_bridge_raw_cap * sizeof(double));",
                "    }",
                "    g_ff_bridge_raw[g_ff_bridge_raw_len] = raw;",
                "    g_ff_bridge_flt[g_ff_bridge_raw_len] = flt;",
                "    g_ff_bridge_raw_len++;",
                "}",
                "",
                "static void ff_bridge_dump_exit(void) {",
                '    const char *out_path = getenv("FF_BRIDGE_OUT");',
                "    if (!out_path || !out_path[0]) return;",
                '    FILE *fp = fopen(out_path, "w");',
                "    if (!fp) return;",
                "#ifdef FF_TRACK_OVERFLOW",
                "    uint64_t ovf = (uint64_t)g_ff_overflow_count;",
                "#else",
                "    uint64_t ovf = 0;",
                "#endif",
                '    fprintf(fp, "{\\n  \\"overflow_count\\": %llu,\\n  \\"raw_outputs\\": [", (unsigned long long)ovf);',
                "    for (size_t i = 0; i < g_ff_bridge_raw_len; i++) {",
                '        if (i > 0) fprintf(fp, ", ");',
                '        fprintf(fp, "%lld", (long long)g_ff_bridge_raw[i]);',
                "    }",
                '    fprintf(fp, "],\\n  \\"values\\": [");',
                "    for (size_t i = 0; i < g_ff_bridge_raw_len; i++) {",
                '        if (i > 0) fprintf(fp, ", ");',
                '        fprintf(fp, "%.17g", g_ff_bridge_flt[i]);',
                "    }",
                '    fprintf(fp, "]\\n}\\n");',
                "    fclose(fp);",
                "}",
                "",
                "__attribute__((constructor))",
                "static void ff_bridge_init_atexit(void) {",
                "    atexit(ff_bridge_dump_exit);",
                "}",
                "",
            ]
        )

        ordered_structs = self._topo_structs()

        # Emit FFOrig_<Struct> definitions matching original float struct layout
        for sdef in ordered_structs:
            tname = sdef.typedef_name or sdef.name
            lines.append("typedef struct {")
            for fld in sdef.fields:
                if fld.ctype.is_struct:
                    ft = CType(
                        base="struct",
                        struct_name=f"FFOrig_{fld.ctype.struct_name}",
                        ptr_depth=fld.ctype.ptr_depth,
                        is_const=fld.ctype.is_const,
                        array_size=fld.ctype.array_size,
                    )
                    lines.append(f"    {ft.c_spelling(fld.name)};")
                else:
                    lines.append(f"    {fld.ctype.c_spelling(fld.name)};")
            lines.append(f"}} FFOrig_{tname};")
            lines.append("")

        # Emit conversion & logging helpers for each struct
        for sdef in ordered_structs:
            tname = sdef.typedef_name or sdef.name
            lines.append(f"static void ff_bridge_to_fixed_{tname}(const FFOrig_{tname} *src, {tname} *dst) {{")
            for fld in sdef.fields:
                if fld.ctype.is_float_scalar:
                    q = self.plan.get_format(fld.field_id)
                    lines.append(f"    dst->{fld.name} = ff_from_float_q{q.bits}((double)src->{fld.name}, {q.frac});")
                elif fld.ctype.is_float_like and isinstance(fld.ctype.array_size, int):
                    q = self.plan.get_format(fld.field_id)
                    lines.append(f"    for (int _i = 0; _i < {fld.ctype.array_size}; _i++) {{")
                    lines.append(f"        dst->{fld.name}[_i] = ff_from_float_q{q.bits}((double)src->{fld.name}[_i], {q.frac});")
                    lines.append("    }")
                elif fld.ctype.is_float_ptr:
                    lines.append(f"    dst->{fld.name} = NULL;")
                elif fld.ctype.is_struct and fld.ctype.ptr_depth == 0:
                    if isinstance(fld.ctype.array_size, int):
                        lines.append(f"    for (int _i = 0; _i < {fld.ctype.array_size}; _i++) {{")
                        lines.append(f"        ff_bridge_to_fixed_{fld.ctype.struct_name}(&src->{fld.name}[_i], &dst->{fld.name}[_i]);")
                        lines.append("    }")
                    else:
                        lines.append(f"    ff_bridge_to_fixed_{fld.ctype.struct_name}(&src->{fld.name}, &dst->{fld.name});")
                elif fld.ctype.is_struct and fld.ctype.ptr_depth > 0:
                    lines.append(f"    dst->{fld.name} = ({fld.ctype.c_spelling()})src->{fld.name};")
                elif isinstance(fld.ctype.array_size, int):
                    lines.append(f"    memcpy(dst->{fld.name}, src->{fld.name}, sizeof(dst->{fld.name}));")
                else:
                    lines.append(f"    dst->{fld.name} = src->{fld.name};")
            lines.append("}")
            lines.append("")

            lines.append(f"static void ff_bridge_to_orig_{tname}(const {tname} *src, FFOrig_{tname} *dst) {{")
            for fld in sdef.fields:
                if fld.ctype.is_float_scalar:
                    q = self.plan.get_format(fld.field_id)
                    lines.append(f"    dst->{fld.name} = ({fld.ctype.base})ff_to_float((int64_t)src->{fld.name}, {q.frac});")
                elif fld.ctype.is_float_like and isinstance(fld.ctype.array_size, int):
                    q = self.plan.get_format(fld.field_id)
                    lines.append(f"    for (int _i = 0; _i < {fld.ctype.array_size}; _i++) {{")
                    lines.append(
                        f"        dst->{fld.name}[_i] = ({fld.ctype.base})ff_to_float((int64_t)src->{fld.name}[_i], {q.frac});"
                    )
                    lines.append("    }")
                elif fld.ctype.is_float_ptr:
                    lines.append(f"    dst->{fld.name} = NULL;")
                elif fld.ctype.is_struct and fld.ctype.ptr_depth == 0:
                    if isinstance(fld.ctype.array_size, int):
                        lines.append(f"    for (int _i = 0; _i < {fld.ctype.array_size}; _i++) {{")
                        lines.append(f"        ff_bridge_to_orig_{fld.ctype.struct_name}(&src->{fld.name}[_i], &dst->{fld.name}[_i]);")
                        lines.append("    }")
                    else:
                        lines.append(f"    ff_bridge_to_orig_{fld.ctype.struct_name}(&src->{fld.name}, &dst->{fld.name});")
                elif fld.ctype.is_struct and fld.ctype.ptr_depth > 0:
                    stars = "*" * fld.ctype.ptr_depth
                    lines.append(f"    dst->{fld.name} = (FFOrig_{fld.ctype.struct_name} {stars})src->{fld.name};")
                elif isinstance(fld.ctype.array_size, int):
                    lines.append(f"    memcpy(dst->{fld.name}, src->{fld.name}, sizeof(dst->{fld.name}));")
                else:
                    lines.append(f"    dst->{fld.name} = src->{fld.name};")
            lines.append("}")
            lines.append("")

            lines.append(f"static void ff_bridge_log_struct_{tname}(const {tname} *s) {{")
            for fld in sdef.fields:
                if fld.ctype.is_float_scalar:
                    q = self.plan.get_format(fld.field_id)
                    lines.append(
                        f"    ff_bridge_log_val((int64_t)s->{fld.name}, ff_to_float((int64_t)s->{fld.name}, {q.frac}));"
                    )
                elif fld.ctype.is_float_like and isinstance(fld.ctype.array_size, int):
                    q = self.plan.get_format(fld.field_id)
                    lines.append(f"    for (int _i = 0; _i < {fld.ctype.array_size}; _i++) {{")
                    lines.append(
                        f"        ff_bridge_log_val((int64_t)s->{fld.name}[_i], ff_to_float((int64_t)s->{fld.name}[_i], {q.frac}));"
                    )
                    lines.append("    }")
                elif fld.ctype.is_struct and fld.ctype.ptr_depth == 0 and fld.ctype.array_size is None:
                    lines.append(f"    ff_bridge_log_struct_{fld.ctype.struct_name}(&s->{fld.name});")
            lines.append("}")
            lines.append("")

            if self._struct_has_float_ptr(tname):
                lines.extend(
                    [
                        f"typedef struct {{ const void *key; {tname} *fx; }} FFShadow_{tname};",
                        f"static FFShadow_{tname} g_ff_shadow_{tname}[16];",
                        f"static {tname} *ff_bridge_shadow_{tname}(const void *key, int *is_new) {{",
                        "    for (int _i = 0; _i < 16; _i++) {",
                        f"        if (g_ff_shadow_{tname}[_i].key == key) {{",
                        "            if (is_new) *is_new = 0;",
                        f"            return g_ff_shadow_{tname}[_i].fx;",
                        "        }",
                        f"        if (g_ff_shadow_{tname}[_i].key == NULL) {{",
                        f"            g_ff_shadow_{tname}[_i].key = key;",
                        f"            g_ff_shadow_{tname}[_i].fx = ({tname} *)calloc(1, sizeof({tname}));",
                        "            if (is_new) *is_new = 1;",
                        f"            return g_ff_shadow_{tname}[_i].fx;",
                        "        }",
                        "    }",
                        "    if (is_new) *is_new = 1;",
                        f"    return ({tname} *)calloc(1, sizeof({tname}));",
                        "}",
                        "",
                    ]
                )

        # Forward-declare exported fixed functions that had no header prototype (e.g. headerless .c files)
        for fn in self._exported_functions():
            if not fn.declared_in:
                lines.append(f"{FixedCEmitter(self.project, self.plan)._emit_fn_signature(fn)};")
        if any(not fn.declared_in for fn in self._exported_functions()):
            lines.append("")

        # Emit bridge wrappers for exported functions
        for fn in self._exported_functions():
            lines.extend(self._emit_bridge_func(fn))
            lines.append("")

        return "\n".join(lines)

    def _analyze_struct_ptr_params(self, fn: FunctionDef) -> Tuple[Set[str], Set[str]]:
        indexed: Set[str] = set()
        written: Set[str] = set()
        struct_params = {p.name for p in fn.params if p.ctype.is_struct_ptr}
        if not struct_params or fn.body is None:
            return indexed, written

        def indexed_base(e: Expr) -> Optional[str]:
            if isinstance(e, VarRef):
                return e.name
            if isinstance(e, CastExpr):
                return indexed_base(e.operand)
            if isinstance(e, ArraySubscript):
                return indexed_base(e.base)
            return None

        def root_name(e: Expr) -> Optional[str]:
            if isinstance(e, VarRef):
                return e.name
            if isinstance(e, CastExpr):
                return root_name(e.operand)
            if isinstance(e, MemberAccess):
                return root_name(e.base)
            if isinstance(e, ArraySubscript):
                return root_name(e.base)
            return None

        def walk_expr(e: Expr) -> None:
            if isinstance(e, ArraySubscript):
                rn = indexed_base(e.base)
                if rn in struct_params:
                    indexed.add(rn)
                walk_expr(e.base)
                walk_expr(e.index)
            elif isinstance(e, BinaryOp):
                if e.op in ("=", "+=", "-=", "*=", "/="):
                    rn = root_name(e.lhs)
                    if rn in struct_params:
                        written.add(rn)
                walk_expr(e.lhs)
                walk_expr(e.rhs)
            elif isinstance(e, UnaryOp):
                walk_expr(e.operand)
            elif isinstance(e, TernaryOp):
                walk_expr(e.cond)
                walk_expr(e.then_expr)
                walk_expr(e.else_expr)
            elif isinstance(e, CallExpr):
                for a in e.args:
                    walk_expr(a)
            elif isinstance(e, CastExpr):
                walk_expr(e.operand)
            elif isinstance(e, MemberAccess):
                walk_expr(e.base)
            elif isinstance(e, CompoundLiteralExpr):
                for el in e.elements:
                    walk_expr(el)

        def walk_stmt(s: Stmt) -> None:
            if isinstance(s, BlockStmt):
                for c in s.stmts:
                    walk_stmt(c)
            elif isinstance(s, VarDeclStmt) and s.init is not None:
                walk_expr(s.init)
            elif isinstance(s, ExprStmt):
                walk_expr(s.expr)
            elif isinstance(s, IfStmt):
                walk_expr(s.cond)
                walk_stmt(s.then_branch)
                if s.else_branch is not None:
                    walk_stmt(s.else_branch)
            elif isinstance(s, ForStmt):
                if s.init is not None:
                    walk_stmt(s.init)
                if s.cond is not None:
                    walk_expr(s.cond)
                if s.inc is not None:
                    walk_expr(s.inc)
                walk_stmt(s.body)
            elif isinstance(s, (WhileStmt, DoWhileStmt)):
                walk_expr(s.cond)
                walk_stmt(s.body)
            elif isinstance(s, SwitchStmt):
                walk_expr(s.cond)
                walk_stmt(s.body)
            elif isinstance(s, CaseStmt):
                walk_expr(s.value)
                walk_stmt(s.body)
            elif isinstance(s, DefaultStmt):
                walk_stmt(s.body)
            elif isinstance(s, ReturnStmt) and s.value is not None:
                walk_expr(s.value)

        walk_stmt(fn.body)
        return indexed, written

    def _struct_has_float_ptr(self, sname: str, seen: Optional[Set[str]] = None) -> bool:
        if seen is None:
            seen = set()
        if sname in seen or sname not in self.project.structs:
            return False
        seen.add(sname)
        sdef = self.project.structs[sname]
        for fld in sdef.fields:
            if fld.ctype.is_float_ptr and fld.ctype.array_size is None:
                return True
            if fld.ctype.is_struct and fld.ctype.ptr_depth == 0 and fld.ctype.struct_name:
                if self._struct_has_float_ptr(fld.ctype.struct_name, seen):
                    return True
        return False

    def _find_len_expr(self, fn: FunctionDef) -> str:
        for cand in _LEN_PARAM_NAMES:
            for p in fn.params:
                if p.name == cand and not p.ctype.is_float_like and p.ctype.ptr_depth == 0:
                    return p.name
        for p in fn.params:
            if p.ctype.base in ("int", "size_t", "unsigned int", "unsigned long", "long") and p.ctype.ptr_depth == 0:
                return p.name
        return "1"

    def _emit_bridge_func(self, fn: FunctionDef) -> List[str]:
        orig_params: List[str] = []
        for p in fn.params:
            if p.ctype.is_struct:
                ft = CType(
                    base="struct",
                    struct_name=f"FFOrig_{p.ctype.struct_name}",
                    ptr_depth=p.ctype.ptr_depth,
                    is_const=p.ctype.is_const,
                    array_size=p.ctype.array_size,
                )
                orig_params.append(ft.c_spelling(p.name))
            else:
                orig_params.append(p.ctype.c_spelling(p.name))
        params_str = ", ".join(orig_params) if orig_params else "void"
        ret_str = fn.return_type.c_spelling()

        lines: List[str] = [f"{ret_str} ff_bridge_{fn.name}({params_str}) {{"]
        len_expr = self._find_len_expr(fn)
        indexed_structs, written_structs = self._analyze_struct_ptr_params(fn)

        call_args: List[str] = []
        post_lines: List[str] = []
        free_lines: List[str] = []

        for p in fn.params:
            if p.ctype.is_struct_ptr:
                sname = p.ctype.struct_name
                if p.name in indexed_structs:
                    lines.append(f"    int _len_{p.name} = (int)({len_expr}) > 0 ? (int)({len_expr}) : 1;")
                    lines.append(f"    {sname} *_fx_{p.name} = ({sname} *)calloc((size_t)_len_{p.name}, sizeof({sname}));")
                    lines.append(f"    for (int _i = 0; _i < _len_{p.name}; _i++) {{")
                    lines.append(f"        ff_bridge_to_fixed_{sname}(&{p.name}[_i], &_fx_{p.name}[_i]);")
                    lines.append("    }")
                    call_args.append(f"_fx_{p.name}")
                    if not p.ctype.is_const and p.name in written_structs:
                        post_lines.append(f"    for (int _i = 0; _i < _len_{p.name}; _i++) {{")
                        post_lines.append(f"        ff_bridge_log_struct_{sname}(&_fx_{p.name}[_i]);")
                        post_lines.append(f"        ff_bridge_to_orig_{sname}(&_fx_{p.name}[_i], &{p.name}[_i]);")
                        post_lines.append("    }")
                    free_lines.append(f"    free(_fx_{p.name});")
                elif self._struct_has_float_ptr(sname):
                    lines.append(f"    int _is_new_{p.name} = 0;")
                    lines.append(
                        f"    {sname} *_fx_{p.name} = ff_bridge_shadow_{sname}((const void *){p.name}, &_is_new_{p.name});"
                    )
                    lines.append(f"    if (_is_new_{p.name}) {{")
                    lines.append(f"        ff_bridge_to_fixed_{sname}({p.name}, _fx_{p.name});")
                    lines.append("    }")
                    call_args.append(f"_fx_{p.name}")
                    if not p.ctype.is_const:
                        post_lines.append(f"    ff_bridge_to_orig_{sname}(_fx_{p.name}, {p.name});")
                else:
                    lines.append(f"    {sname} _fx_{p.name};")
                    lines.append(f"    ff_bridge_to_fixed_{sname}({p.name}, &_fx_{p.name});")
                    call_args.append(f"&_fx_{p.name}")
                    if not p.ctype.is_const:
                        post_lines.append(f"    ff_bridge_to_orig_{sname}(&_fx_{p.name}, {p.name});")
            elif p.ctype.is_float_ptr:
                q = self.plan.get_format(p.param_id)
                lines.append(f"    int _len_{p.name} = (int)({len_expr}) > 0 ? (int)({len_expr}) : 1;")
                lines.append(f"    {q.c_type} *_fx_{p.name} = ({q.c_type} *)calloc((size_t)_len_{p.name}, sizeof({q.c_type}));")
                lines.append(f"    for (int _i = 0; _i < _len_{p.name}; _i++) {{")
                lines.append(f"        _fx_{p.name}[_i] = ff_from_float_q{q.bits}((double){p.name}[_i], {q.frac});")
                lines.append("    }")
                call_args.append(f"_fx_{p.name}")
                if not p.ctype.is_const:
                    post_lines.append(f"    for (int _i = 0; _i < _len_{p.name}; _i++) {{")
                    post_lines.append(
                        f"        double _fv = ff_to_float((int64_t)_fx_{p.name}[_i], {q.frac});"
                    )
                    post_lines.append(f"        ff_bridge_log_val((int64_t)_fx_{p.name}[_i], _fv);")
                    post_lines.append(f"        {p.name}[_i] = ({p.ctype.base})_fv;")
                    post_lines.append("    }")
                free_lines.append(f"    free(_fx_{p.name});")
            elif p.ctype.is_float_scalar:
                q = self.plan.get_format(p.param_id)
                lines.append(f"    {q.c_type} _fx_{p.name} = ff_from_float_q{q.bits}((double){p.name}, {q.frac});")
                call_args.append(f"_fx_{p.name}")
            else:
                call_args.append(p.name)

        call_str = f"{fn.name}({', '.join(call_args)})"
        if fn.return_type.is_float_scalar:
            rq = self.plan.return_formats.get(fn.name, QFormat(32, 24))
            lines.append(f"    {rq.c_type} _fx_ret = {call_str};")
            lines.append(f"    double _fv_ret = ff_to_float((int64_t)_fx_ret, {rq.frac});")
            lines.append("    ff_bridge_log_val((int64_t)_fx_ret, _fv_ret);")
            lines.extend(post_lines)
            lines.extend(free_lines)
            lines.append(f"    return ({fn.return_type.base})_fv_ret;")
        elif fn.return_type.base == "void":
            lines.append(f"    {call_str};")
            lines.extend(post_lines)
            lines.extend(free_lines)
        else:
            lines.append(f"    {ret_str} _ret = {call_str};")
            lines.extend(post_lines)
            lines.extend(free_lines)
            lines.append("    return _ret;")

        lines.append("}")
        return lines

    def _topo_structs(self) -> List[StructDef]:
        visited: Set[str] = set()
        order: List[StructDef] = []

        def visit(name: str) -> None:
            if name in visited or name not in self.project.structs:
                return
            visited.add(name)
            sdef = self.project.structs[name]
            for fld in sdef.fields:
                if fld.ctype.is_struct and fld.ctype.struct_name:
                    visit(fld.ctype.struct_name)
            order.append(sdef)

        for sname in self.project.structs:
            visit(sname)
        return order

    def emit_float_capture_c(self) -> str:
        """Emit float-side capture wrappers matching ff_bridge_redirect.h in exact call/sample order."""
        lines: List[str] = []
        for hpath in self.project.headers:
            lines.append(f'#include "{os.path.basename(hpath)}"')
        lines.extend(
            [
                "#include <stdio.h>",
                "#include <stdlib.h>",
                "",
                "static double *g_ff_ref_vals = NULL;",
                "static size_t g_ff_ref_len = 0;",
                "static size_t g_ff_ref_cap = 0;",
                "",
                "static void ff_ref_log_val(double v) {",
                "    if (g_ff_ref_len >= g_ff_ref_cap) {",
                "        g_ff_ref_cap = g_ff_ref_cap ? g_ff_ref_cap * 2 : 1024;",
                "        g_ff_ref_vals = (double *)realloc(g_ff_ref_vals, g_ff_ref_cap * sizeof(double));",
                "    }",
                "    g_ff_ref_vals[g_ff_ref_len++] = v;",
                "}",
                "",
                "static void ff_ref_dump_exit(void) {",
                '    const char *out_path = getenv("FF_BRIDGE_OUT");',
                "    if (!out_path || !out_path[0]) return;",
                '    FILE *fp = fopen(out_path, "w");',
                "    if (!fp) return;",
                '    fprintf(fp, "{\\n  \\"values\\": [");',
                "    for (size_t i = 0; i < g_ff_ref_len; i++) {",
                '        if (i > 0) fprintf(fp, ", ");',
                '        fprintf(fp, "%.17g", g_ff_ref_vals[i]);',
                "    }",
                '    fprintf(fp, "]\\n}\\n");',
                "    fclose(fp);",
                "}",
                "",
                "__attribute__((constructor))",
                "static void ff_ref_init_atexit(void) {",
                "    atexit(ff_ref_dump_exit);",
                "}",
                "",
            ]
        )

        for sdef in self._topo_structs():
            tname = sdef.typedef_name or sdef.name
            lines.append(f"static void ff_ref_log_struct_{tname}(const {tname} *s) {{")
            for fld in sdef.fields:
                if fld.ctype.is_float_scalar:
                    lines.append(f"    ff_ref_log_val((double)s->{fld.name});")
                elif fld.ctype.is_float_like and fld.ctype.array_size is not None:
                    lines.append(f"    for (int _i = 0; _i < {fld.ctype.array_size}; _i++) {{")
                    lines.append(f"        ff_ref_log_val((double)s->{fld.name}[_i]);")
                    lines.append("    }")
                elif fld.ctype.is_struct and fld.ctype.ptr_depth == 0 and fld.ctype.array_size is None:
                    lines.append(f"    ff_ref_log_struct_{fld.ctype.struct_name}(&s->{fld.name});")
            lines.append("}")
            lines.append("")

        for fn in self._exported_functions():
            if not fn.declared_in:
                pstr = ", ".join(p.ctype.c_spelling(p.name) for p in fn.params) if fn.params else "void"
                lines.append(f"{fn.return_type.c_spelling()} {fn.name}({pstr});")
        if any(not fn.declared_in for fn in self._exported_functions()):
            lines.append("")

        for fn in self._exported_functions():
            params_str = ", ".join(p.ctype.c_spelling(p.name) for p in fn.params) if fn.params else "void"
            ret_str = fn.return_type.c_spelling()
            lines.append(f"{ret_str} ff_bridge_{fn.name}({params_str}) {{")
            len_expr = self._find_len_expr(fn)
            indexed_structs, written_structs = self._analyze_struct_ptr_params(fn)
            call_str = f"{fn.name}({', '.join(p.name for p in fn.params)})"
            post: List[str] = []
            for p in fn.params:
                if p.ctype.is_float_ptr and not p.ctype.is_const:
                    post.append(f"    for (int _i = 0; _i < ((int)({len_expr}) > 0 ? (int)({len_expr}) : 1); _i++) {{")
                    post.append(f"        ff_ref_log_val((double){p.name}[_i]);")
                    post.append("    }")
                elif p.ctype.is_struct_ptr and not p.ctype.is_const and p.name in indexed_structs and p.name in written_structs:
                    sname = p.ctype.struct_name
                    post.append(f"    for (int _i = 0; _i < ((int)({len_expr}) > 0 ? (int)({len_expr}) : 1); _i++) {{")
                    post.append(f"        ff_ref_log_struct_{sname}(&{p.name}[_i]);")
                    post.append("    }")
            if fn.return_type.is_float_scalar:
                lines.append(f"    {ret_str} _ret = {call_str};")
                lines.append("    ff_ref_log_val((double)_ret);")
                lines.extend(post)
                lines.append("    return _ret;")
            elif fn.return_type.base == "void":
                lines.append(f"    {call_str};")
                lines.extend(post)
            else:
                lines.append(f"    {ret_str} _ret = {call_str};")
                lines.extend(post)
                lines.append("    return _ret;")
            lines.append("}")
            lines.append("")

        return "\n".join(lines)


def emit_fixed_project(
    project: ProjectIR,
    plan: QuantPlan,
    out_dir: str,
    backend: str = "auto",
    vec_report: Optional[VectorizeReport] = None,
    emit_bridge: bool = True,
    math_registry: Optional[MathRegistry] = None,
) -> EmitResult:
    """Emit standalone fixed-point C/H files, runtime headers, optional bridge, and manifest.json."""
    os.makedirs(out_dir, exist_ok=True)
    res = EmitResult(out_dir=out_dir)

    # 1. Copy runtime headers
    for hdr in _RUNTIME_HEADERS:
        src = os.path.join(_RUNTIME_DIR, hdr)
        dst = os.path.join(out_dir, hdr)
        shutil.copy2(src, dst)
        res.h_files.append(dst)

    emitter = FixedCEmitter(project=project, plan=plan, math_registry=math_registry)

    # 2. Emit converted project headers
    for hpath, hu in project.headers.items():
        dst_h = os.path.join(out_dir, os.path.basename(hpath))
        with open(dst_h, "w", encoding="utf-8") as f:
            f.write(emitter.emit_header(hpath, hu))
        res.h_files.append(dst_h)

    # 3. Emit converted project .c files
    for tu_path, tu in project.units.items():
        dst_c = os.path.join(out_dir, os.path.basename(tu_path))
        with open(dst_c, "w", encoding="utf-8") as f:
            f.write(emitter.emit_tu(tu))
        res.c_files.append(dst_c)

    # 4. Emit verification bridge (separate from pure fixed-point files)
    if emit_bridge:
        bridge = BridgeEmitter(project=project, plan=plan)
        bridge_c = os.path.join(out_dir, "ff_bridge.c")
        redirect_h = os.path.join(out_dir, "ff_bridge_redirect.h")
        with open(bridge_c, "w", encoding="utf-8") as f:
            f.write(bridge.emit_bridge_c())
        with open(redirect_h, "w", encoding="utf-8") as f:
            f.write(bridge.emit_redirect_header())
        res.bridge_c = bridge_c
        res.bridge_redirect_h = redirect_h

    # 5. Write manifest.json
    manifest_path = os.path.join(out_dir, "manifest.json")
    manifest = {
        "backend": backend,
        "quant_plan": plan.to_dict(),
        "vectorized_loops": vec_report.to_list() if vec_report else [],
        "c_files": [os.path.basename(p) for p in res.c_files],
        "h_files": [os.path.basename(p) for p in res.h_files],
    }
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    res.manifest_path = manifest_path
    return res
