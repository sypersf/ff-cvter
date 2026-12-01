from __future__ import annotations

from dataclasses import dataclass, field
import json
import os
import shutil
from typing import Dict, List, Optional, Tuple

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
    IfStmt,
    InitListExpr,
    IntLit,
    MemberAccess,
    ProjectIR,
    ReturnStmt,
    SizeofExpr,
    Stmt,
    StructDef,
    SwitchStmt,
    TernaryOp,
    TranslationUnit,
    UnaryOp,
    VarDeclStmt,
    VarRef,
    WhileStmt,
)
from ff_cvter.ir.types import CType


@dataclass
class ValueStats:
    value_id: str
    min_val: float
    max_val: float
    max_abs: float
    rms: float
    count: int
    nan_inf: int = 0

    def merge(self, other: ValueStats) -> ValueStats:
        if other.count == 0:
            return self
        if self.count == 0:
            return other
        tot = self.count + other.count
        mean_sq = (self.rms * self.rms * self.count + other.rms * other.rms * other.count) / tot
        return ValueStats(
            value_id=self.value_id,
            min_val=min(self.min_val, other.min_val),
            max_val=max(self.max_val, other.max_val),
            max_abs=max(self.max_abs, other.max_abs),
            rms=mean_sq ** 0.5,
            count=tot,
            nan_inf=self.nan_inf + other.nan_inf,
        )


@dataclass
class ProfileData:
    stats: Dict[str, ValueStats] = field(default_factory=dict)

    def get(self, value_id: str) -> Optional[ValueStats]:
        return self.stats.get(value_id)

    def to_dict(self) -> Dict[str, object]:
        return {
            vid: {
                "min": s.min_val,
                "max": s.max_val,
                "max_abs": s.max_abs,
                "rms": s.rms,
                "count": s.count,
                "nan_inf": s.nan_inf,
            }
            for vid, s in sorted(self.stats.items())
        }

    @classmethod
    def from_json_file(cls, path: str) -> ProfileData:
        with open(path, "r", encoding="utf-8") as f:
            raw = json.load(f)
        out: Dict[str, ValueStats] = {}
        for vid, entry in raw.items():
            out[vid] = ValueStats(
                value_id=vid,
                min_val=float(entry["min"]),
                max_val=float(entry["max"]),
                max_abs=float(entry["max_abs"]),
                rms=float(entry["rms"]),
                count=int(entry["count"]),
                nan_inf=int(entry.get("nan_inf", 0)),
            )
        return cls(stats=out)


_PROBE_RT_H = """#ifndef FF_PROBE_RT_H
#define FF_PROBE_RT_H

#include <math.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

void ff_probe_record(int slot, double val);

static inline float ff_probe_f(int slot, float val) {
    ff_probe_record(slot, (double)val);
    return val;
}

static inline double ff_probe_d(int slot, double val) {
    ff_probe_record(slot, val);
    return val;
}

#ifdef __cplusplus
}
#endif

#endif /* FF_PROBE_RT_H */
"""


def _build_probe_rt_c(slot_names: List[str]) -> str:
    escaped = ",\n    ".join(json.dumps(name) for name in slot_names)
    if not escaped:
        escaped = '""'
    num_slots = max(1, len(slot_names))
    return f"""#include "ff_probe_rt.h"
#include <float.h>
#include <stdio.h>
#include <stdlib.h>

typedef struct {{
    double min_val;
    double max_val;
    double max_abs;
    double sum_sq;
    uint64_t count;
    uint64_t nan_inf;
}} FFProbeSlot;

static const int g_ff_num_slots = {len(slot_names)};
static const char *g_ff_slot_names[{num_slots}] = {{
    {escaped}
}};
static FFProbeSlot g_ff_slots[{num_slots}];
static int g_ff_initialized = 0;

static void ff_probe_init_slots(void) {{
    if (g_ff_initialized) return;
    g_ff_initialized = 1;
    for (int i = 0; i < g_ff_num_slots; i++) {{
        g_ff_slots[i].min_val = DBL_MAX;
        g_ff_slots[i].max_val = -DBL_MAX;
        g_ff_slots[i].max_abs = 0.0;
        g_ff_slots[i].sum_sq = 0.0;
        g_ff_slots[i].count = 0;
        g_ff_slots[i].nan_inf = 0;
    }}
}}

void ff_probe_record(int slot, double val) {{
    if (!g_ff_initialized) ff_probe_init_slots();
    if (slot < 0 || slot >= g_ff_num_slots) return;
    FFProbeSlot *s = &g_ff_slots[slot];
    if (isnan(val) || isinf(val)) {{
        s->nan_inf++;
        return;
    }}
    if (val < s->min_val) s->min_val = val;
    if (val > s->max_val) s->max_val = val;
    double av = val < 0.0 ? -val : val;
    if (av > s->max_abs) s->max_abs = av;
    s->sum_sq += val * val;
    s->count++;
}}

static void ff_probe_write_json(void) {{
    const char *out_path = getenv("FF_PROFILE_OUT");
    if (!out_path || !out_path[0]) return;
    FILE *fp = fopen(out_path, "w");
    if (!fp) return;
    fprintf(fp, "{{\\n");
    int first = 1;
    for (int i = 0; i < g_ff_num_slots; i++) {{
        FFProbeSlot *s = &g_ff_slots[i];
        if (s->count == 0 && s->nan_inf == 0) continue;
        if (!first) fprintf(fp, ",\\n");
        first = 0;
        double minv = s->count ? s->min_val : 0.0;
        double maxv = s->count ? s->max_val : 0.0;
        double rms = s->count ? sqrt(s->sum_sq / (double)s->count) : 0.0;
        fprintf(
            fp,
            "  \\"%s\\": {{\\"min\\": %.17g, \\"max\\": %.17g, \\"max_abs\\": %.17g, \\"rms\\": %.17g, \\"count\\": %llu, \\"nan_inf\\": %llu}}",
            g_ff_slot_names[i],
            minv,
            maxv,
            s->max_abs,
            rms,
            (unsigned long long)s->count,
            (unsigned long long)s->nan_inf
        );
    }}
    fprintf(fp, "\\n}}\\n");
    fclose(fp);
}}

__attribute__((constructor))
static void ff_probe_register(void) {{
    ff_probe_init_slots();
    atexit(ff_probe_write_json);
}}
"""


class _ProbeEmitter:
    def __init__(self, project: ProjectIR) -> None:
        self.project = project
        self.slot_names: List[str] = []
        self.slot_map: Dict[str, int] = {}

    def slot_for(self, value_id: str) -> int:
        if value_id not in self.slot_map:
            self.slot_map[value_id] = len(self.slot_names)
            self.slot_names.append(value_id)
        return self.slot_map[value_id]

    def _probe_wrap(self, value_id: str, ctype: CType, code: str) -> str:
        if not ctype.is_float_scalar:
            return code
        slot = self.slot_for(value_id)
        fn = "ff_probe_d" if ctype.base == "double" else "ff_probe_f"
        return f"{fn}({slot}, {code})"

    def _resolve_array_target_id(self, expr: Expr) -> Optional[str]:
        if isinstance(expr, VarRef):
            return expr.target_id
        if isinstance(expr, MemberAccess):
            return expr.target_id
        if isinstance(expr, CastExpr):
            return self._resolve_array_target_id(expr.operand)
        return None

    def emit_tu(self, tu: TranslationUnit) -> str:
        lines: List[str] = ['#include "ff_probe_rt.h"']
        real_tu = os.path.realpath(tu.path)
        header_fns = [
            fname
            for fname in tu.functions
            if fname in self.project.functions
            and os.path.realpath(self.project.functions[fname].loc.file) != real_tu
        ]
        for fn_name in header_fns:
            lines.append(f"#define {fn_name} __ff_orig_{fn_name}")
        for inc in tu.includes:
            lines.append(f"#include {inc}")
        for fn_name in header_fns:
            lines.append(f"#undef {fn_name}")
        for mac in tu.macros:
            lines.append(mac)
        lines.append("")

        for gname in tu.globals:
            g = self.project.globals[gname]
            lines.append(self._emit_global(g))
        if tu.globals:
            lines.append("")

        for fname in tu.functions:
            fn = self.project.functions[fname]
            if fn.body is not None:
                prefix = "static " if fn.is_static else ""
                pstr = ", ".join(p.ctype.c_spelling(p.name) for p in fn.params) if fn.params else "void"
                lines.append(f"{prefix}{fn.return_type.c_spelling()} {fn.name}({pstr});")
        if tu.functions:
            lines.append("")

        for fname in tu.functions:
            fn = self.project.functions[fname]
            if fn.body is not None:
                lines.append(self._emit_function(fn))
                lines.append("")
        return "\n".join(lines)

    def _emit_global(self, g: GlobalVar) -> str:
        prefix = "static " if g.is_static else ""
        decl = g.ctype.c_spelling(g.name)
        if g.init is not None:
            return f"{prefix}{decl} = {self._emit_expr(g.init, allow_probe=False)};"
        return f"{prefix}{decl};"

    def _emit_function(self, fn: FunctionDef) -> str:
        prefix = "static " if fn.is_static else ""
        params_str = ", ".join(p.ctype.c_spelling(p.name) for p in fn.params) if fn.params else "void"
        header = f"{prefix}{fn.return_type.c_spelling()} {fn.name}({params_str}) {{"
        out: List[str] = [header]
        # Probe scalar float parameters on entry
        for p in fn.params:
            if p.ctype.is_float_scalar:
                slot = self.slot_for(p.param_id)
                probe_fn = "ff_probe_d" if p.ctype.base == "double" else "ff_probe_f"
                out.append(f"    (void){probe_fn}({slot}, {p.name});")
        if fn.body:
            for st in fn.body.stmts:
                out.append(self._emit_stmt(st, indent=1))
        out.append("}")
        return "\n".join(out)

    def _emit_stmt(self, stmt: Stmt, indent: int) -> str:
        pad = "    " * indent
        if isinstance(stmt, BlockStmt):
            inner = "\n".join(self._emit_stmt(s, indent + 1) for s in stmt.stmts)
            return f"{pad}{{\n{inner}\n{pad}}}"
        if isinstance(stmt, VarDeclStmt):
            decl = stmt.ctype.c_spelling(stmt.name)
            if stmt.init is not None:
                init_code = self._emit_expr(stmt.init)
                if stmt.ctype.is_float_scalar:
                    init_code = self._probe_wrap(stmt.var_id, stmt.ctype, init_code)
                return f"{pad}{decl} = {init_code};"
            return f"{pad}{decl};"
        if isinstance(stmt, ExprStmt):
            return f"{pad}{self._emit_expr(stmt.expr)};"
        if isinstance(stmt, IfStmt):
            cond = self._emit_expr(stmt.cond)
            then_code = self._emit_stmt_block(stmt.then_branch, indent)
            if stmt.else_branch is not None:
                else_code = self._emit_stmt_block(stmt.else_branch, indent)
                return f"{pad}if ({cond}) {then_code} else {else_code}"
            return f"{pad}if ({cond}) {then_code}"
        if isinstance(stmt, ForStmt):
            init_s = ""
            if stmt.init is not None:
                if isinstance(stmt.init, VarDeclStmt):
                    init_s = stmt.init.ctype.c_spelling(stmt.init.name)
                    if stmt.init.init is not None:
                        init_s += f" = {self._emit_expr(stmt.init.init)}"
                elif isinstance(stmt.init, ExprStmt):
                    init_s = self._emit_expr(stmt.init.expr)
            cond_s = self._emit_expr(stmt.cond) if stmt.cond is not None else ""
            inc_s = self._emit_expr(stmt.inc) if stmt.inc is not None else ""
            body_s = self._emit_stmt_block(stmt.body, indent)
            return f"{pad}for ({init_s}; {cond_s}; {inc_s}) {body_s}"
        if isinstance(stmt, WhileStmt):
            cond = self._emit_expr(stmt.cond)
            body_s = self._emit_stmt_block(stmt.body, indent)
            return f"{pad}while ({cond}) {body_s}"
        if isinstance(stmt, DoWhileStmt):
            cond = self._emit_expr(stmt.cond)
            body_s = self._emit_stmt_block(stmt.body, indent)
            return f"{pad}do {body_s} while ({cond});"
        if isinstance(stmt, SwitchStmt):
            cond = self._emit_expr(stmt.cond)
            body_s = self._emit_stmt_block(stmt.body, indent)
            return f"{pad}switch ({cond}) {body_s}"
        if isinstance(stmt, CaseStmt):
            val = self._emit_expr(stmt.value, allow_probe=False)
            body_s = self._emit_stmt(stmt.body, indent)
            return f"{pad}case {val}:\n{body_s}"
        if isinstance(stmt, DefaultStmt):
            body_s = self._emit_stmt(stmt.body, indent)
            return f"{pad}default:\n{body_s}"
        if isinstance(stmt, ReturnStmt):
            if stmt.value is not None:
                return f"{pad}return {self._emit_expr(stmt.value)};"
            return f"{pad}return;"
        if isinstance(stmt, BreakStmt):
            return f"{pad}break;"
        if isinstance(stmt, ContinueStmt):
            return f"{pad}continue;"
        raise TypeError(f"Unsupported stmt in probe emitter: {type(stmt)}")

    def _emit_stmt_block(self, stmt: Stmt, indent: int) -> str:
        pad = "    " * indent
        if isinstance(stmt, BlockStmt):
            inner = "\n".join(self._emit_stmt(s, indent + 1) for s in stmt.stmts)
            return f"{{\n{inner}\n{pad}}}"
        inner = self._emit_stmt(stmt, indent + 1)
        return f"{{\n{inner}\n{pad}}}"

    def _emit_lvalue(self, expr: Expr) -> str:
        if isinstance(expr, VarRef):
            return expr.name
        if isinstance(expr, MemberAccess):
            op = "->" if expr.is_arrow else "."
            return f"{self._emit_lvalue(expr.base)}{op}{expr.member}"
        if isinstance(expr, ArraySubscript):
            return f"{self._emit_lvalue(expr.base)}[{self._emit_expr(expr.index)}]"
        if isinstance(expr, UnaryOp) and expr.op == "*":
            return f"*({self._emit_lvalue(expr.operand)})"
        return self._emit_expr(expr, allow_probe=False)

    def _lvalue_target_id(self, expr: Expr) -> Optional[str]:
        if isinstance(expr, VarRef):
            return expr.target_id
        if isinstance(expr, MemberAccess):
            return expr.target_id
        if isinstance(expr, ArraySubscript):
            return self._resolve_array_target_id(expr.base)
        return None

    def _emit_expr(self, expr: Expr, allow_probe: bool = True) -> str:
        if isinstance(expr, FloatLit):
            suffix = "f" if expr.ctype.base == "float" else ""
            return f"{repr(expr.value)}{suffix}"
        if isinstance(expr, IntLit):
            return str(expr.value)
        if isinstance(expr, VarRef):
            code = expr.name
            if allow_probe and expr.ctype.is_float_scalar:
                return self._probe_wrap(expr.target_id, expr.ctype, code)
            return code
        if isinstance(expr, MemberAccess):
            op = "->" if expr.is_arrow else "."
            code = f"({self._emit_expr(expr.base, allow_probe=False)}{op}{expr.member})"
            if allow_probe and expr.ctype.is_float_scalar:
                return self._probe_wrap(expr.target_id, expr.ctype, code)
            return code
        if isinstance(expr, ArraySubscript):
            base_code = self._emit_expr(expr.base, allow_probe=False)
            idx_code = self._emit_expr(expr.index, allow_probe=False)
            code = f"{base_code}[{idx_code}]"
            if allow_probe and expr.ctype.is_float_scalar:
                tid = self._resolve_array_target_id(expr.base)
                if tid:
                    return self._probe_wrap(tid, expr.ctype, code)
            return code
        if isinstance(expr, UnaryOp):
            if expr.op in ("++", "--"):
                inner = self._emit_lvalue(expr.operand)
                return f"({inner}{expr.op})" if expr.is_postfix else f"({expr.op}{inner})"
            if expr.op == "&":
                return f"(&{self._emit_lvalue(expr.operand)})"
            if expr.op == "*":
                code = f"(*{self._emit_expr(expr.operand, allow_probe=False)})"
                return self._probe_wrap(expr.node_id, expr.ctype, code) if allow_probe else code
            code = f"({expr.op}{self._emit_expr(expr.operand, allow_probe=allow_probe)})"
            if allow_probe and expr.ctype.is_float_scalar:
                return self._probe_wrap(expr.node_id, expr.ctype, code)
            return code
        if isinstance(expr, BinaryOp):
            if expr.op in ("=", "+=", "-=", "*=", "/=", "<<=", ">>=", "&=", "|=", "^="):
                lhs_code = self._emit_lvalue(expr.lhs)
                rhs_code = self._emit_expr(expr.rhs, allow_probe=allow_probe)
                assign_code = f"({lhs_code} {expr.op} {rhs_code})"
                if allow_probe and expr.ctype.is_float_scalar:
                    tid = self._lvalue_target_id(expr.lhs)
                    if tid:
                        return self._probe_wrap(tid, expr.ctype, assign_code)
                return assign_code
            lhs_code = self._emit_expr(expr.lhs, allow_probe=allow_probe)
            rhs_code = self._emit_expr(expr.rhs, allow_probe=allow_probe)
            code = f"({lhs_code} {expr.op} {rhs_code})"
            if allow_probe and expr.ctype.is_float_scalar and expr.op in ("+", "-", "*", "/"):
                return self._probe_wrap(expr.node_id, expr.ctype, code)
            return code
        if isinstance(expr, TernaryOp):
            c = self._emit_expr(expr.cond, allow_probe=allow_probe)
            t = self._emit_expr(expr.then_expr, allow_probe=allow_probe)
            e = self._emit_expr(expr.else_expr, allow_probe=allow_probe)
            code = f"({c} ? {t} : {e})"
            if allow_probe and expr.ctype.is_float_scalar:
                return self._probe_wrap(expr.node_id, expr.ctype, code)
            return code
        if isinstance(expr, CallExpr):
            args_s = ", ".join(self._emit_expr(a, allow_probe=allow_probe) for a in expr.args)
            code = f"{expr.callee}({args_s})"
            if allow_probe and expr.ctype.is_float_scalar:
                return self._probe_wrap(expr.node_id, expr.ctype, code)
            return code
        if isinstance(expr, CastExpr):
            inner = self._emit_expr(expr.operand, allow_probe=allow_probe)
            if expr.is_implicit:
                return inner
            return f"(({expr.ctype.c_spelling()}){inner})"
        if isinstance(expr, InitListExpr):
            elems = ", ".join(self._emit_expr(e, allow_probe=False) for e in expr.elements)
            return f"{{{elems}}}"
        if isinstance(expr, CompoundLiteralExpr):
            sdef = self.project.structs.get(expr.ctype.struct_name or "")
            parts: List[str] = []
            for idx, el in enumerate(expr.elements):
                el_code = self._emit_expr(el, allow_probe=allow_probe)
                if allow_probe and sdef and idx < len(sdef.fields):
                    fld = sdef.fields[idx]
                    if fld.ctype.is_float_scalar:
                        el_code = self._probe_wrap(fld.field_id, fld.ctype, el_code)
                parts.append(el_code)
            tname = expr.ctype.c_spelling()
            return f"({tname}){{{', '.join(parts)}}}"
        if isinstance(expr, SizeofExpr):
            if expr.arg_type is not None:
                return f"sizeof({expr.arg_type.c_spelling()})"
            if expr.arg_expr is not None:
                return f"sizeof({self._emit_expr(expr.arg_expr, allow_probe=False)})"
            return "sizeof(int)"
        raise TypeError(f"Unsupported expr in probe emitter: {type(expr)}")


def _extract_const_float_values(expr: Expr) -> List[float]:
    if isinstance(expr, FloatLit):
        return [expr.value]
    if isinstance(expr, IntLit):
        return [float(expr.value)]
    if isinstance(expr, UnaryOp) and expr.op == "-":
        return [-v for v in _extract_const_float_values(expr.operand)]
    if isinstance(expr, CastExpr):
        return _extract_const_float_values(expr.operand)
    if isinstance(expr, InitListExpr):
        vals: List[float] = []
        for el in expr.elements:
            vals.extend(_extract_const_float_values(el))
        return vals
    return []


def collect_static_global_stats(project: ProjectIR) -> Dict[str, ValueStats]:
    stats: Dict[str, ValueStats] = {}
    for g in project.globals.values():
        if g.init is not None and g.ctype.is_float_like:
            vals = _extract_const_float_values(g.init)
            if vals:
                mn = min(vals)
                mx = max(vals)
                ma = max(abs(v) for v in vals)
                rms = (sum(v * v for v in vals) / len(vals)) ** 0.5
                stats[g.var_id] = ValueStats(
                    value_id=g.var_id,
                    min_val=mn,
                    max_val=mx,
                    max_abs=ma,
                    rms=rms,
                    count=len(vals),
                    nan_inf=0,
                )
    return stats


def emit_instrumented_project(project: ProjectIR, out_dir: str) -> List[str]:
    """Emit instrumented C files and probe runtime into out_dir; returns list of .c files."""
    os.makedirs(out_dir, exist_ok=True)
    # Copy all project headers unchanged so driver.c and instrumented .c see original struct layouts
    for hpath in project.headers:
        dst = os.path.join(out_dir, os.path.basename(hpath))
        shutil.copy2(hpath, dst)

    emitter = _ProbeEmitter(project)
    c_files: List[str] = []
    for tu_path, tu in project.units.items():
        code = emitter.emit_tu(tu)
        dst_c = os.path.join(out_dir, os.path.basename(tu_path))
        with open(dst_c, "w", encoding="utf-8") as f:
            f.write(code)
        c_files.append(dst_c)

    with open(os.path.join(out_dir, "ff_probe_rt.h"), "w", encoding="utf-8") as f:
        f.write(_PROBE_RT_H)

    rt_c_path = os.path.join(out_dir, "ff_probe_rt.c")
    with open(rt_c_path, "w", encoding="utf-8") as f:
        f.write(_build_probe_rt_c(emitter.slot_names))
    c_files.append(rt_c_path)
    return c_files
