from __future__ import annotations

import copy
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

from ff_cvter.ir.nodes import (
    ArraySubscript,
    BinaryOp,
    BlockStmt,
    CallExpr,
    CastExpr,
    Expr,
    ExprStmt,
    ForStmt,
    FunctionDef,
    IntLit,
    MemberAccess,
    ProjectIR,
    SimdLoopStmt,
    SourceLoc,
    Stmt,
    UnaryOp,
    VarDeclStmt,
    VarRef,
    WhileStmt,
    IfStmt,
)
from ff_cvter.ir.types import CType, QFormat
from ff_cvter.quantizer.allocator import QuantPlan


@dataclass
class VectorizedLoopInfo:
    func_name: str
    pattern: str
    bits: int
    line: int
    file: str


@dataclass
class VectorizeReport:
    vectorized_loops: List[VectorizedLoopInfo] = field(default_factory=list)

    def to_list(self) -> List[Dict[str, object]]:
        return [
            {
                "function": v.func_name,
                "pattern": v.pattern,
                "bits": v.bits,
                "file": v.file,
                "line": v.line,
            }
            for v in self.vectorized_loops
        ]


def _unwrap_cast(expr: Expr) -> Expr:
    while isinstance(expr, CastExpr):
        expr = expr.operand
    return expr


def _expr_references_var(expr: Expr, var_name: str) -> bool:
    if isinstance(expr, VarRef):
        return expr.name == var_name
    if isinstance(expr, MemberAccess):
        return _expr_references_var(expr.base, var_name)
    if isinstance(expr, ArraySubscript):
        return _expr_references_var(expr.base, var_name) or _expr_references_var(expr.index, var_name)
    if isinstance(expr, UnaryOp):
        return _expr_references_var(expr.operand, var_name)
    if isinstance(expr, BinaryOp):
        return _expr_references_var(expr.lhs, var_name) or _expr_references_var(expr.rhs, var_name)
    if isinstance(expr, CallExpr):
        return any(_expr_references_var(a, var_name) for a in expr.args)
    if isinstance(expr, CastExpr):
        return _expr_references_var(expr.operand, var_name)
    return False


def _match_canonical_for(stmt: ForStmt) -> Optional[Tuple[str, Expr, Expr]]:
    """Match `for (int i = 0; i < N; i++)` -> (ind_var_name, count_expr, single_body_expr)."""
    if stmt.init is None or stmt.cond is None or stmt.inc is None:
        return None

    ind_var: Optional[str] = None
    if isinstance(stmt.init, VarDeclStmt):
        if stmt.init.init is not None and isinstance(_unwrap_cast(stmt.init.init), IntLit):
            if _unwrap_cast(stmt.init.init).value == 0:
                ind_var = stmt.init.name
    elif isinstance(stmt.init, ExprStmt) and isinstance(stmt.init.expr, BinaryOp):
        b = stmt.init.expr
        if b.op == "=" and isinstance(b.lhs, VarRef) and isinstance(_unwrap_cast(b.rhs), IntLit):
            if _unwrap_cast(b.rhs).value == 0:
                ind_var = b.lhs.name
    if not ind_var:
        return None

    # Condition: i < N
    cond = stmt.cond
    if not isinstance(cond, BinaryOp) or cond.op != "<":
        return None
    if not isinstance(_unwrap_cast(cond.lhs), VarRef) or _unwrap_cast(cond.lhs).name != ind_var:
        return None
    count_expr = cond.rhs
    if _expr_references_var(count_expr, ind_var):
        return None

    # Increment: i++ or ++i or i += 1
    inc = stmt.inc
    inc_ok = False
    if isinstance(inc, UnaryOp) and inc.op == "++" and isinstance(inc.operand, VarRef) and inc.operand.name == ind_var:
        inc_ok = True
    elif isinstance(inc, BinaryOp) and inc.op == "+=" and isinstance(inc.lhs, VarRef) and inc.lhs.name == ind_var:
        rhs = _unwrap_cast(inc.rhs)
        if isinstance(rhs, IntLit) and rhs.value == 1:
            inc_ok = True
    if not inc_ok:
        return None

    # Body statements
    if isinstance(stmt.body, BlockStmt):
        body_stmts = list(stmt.body.stmts)
    else:
        body_stmts = [stmt.body]
    if not body_stmts:
        return None

    return ind_var, count_expr, body_stmts


def _subst_vars(expr: Expr, env: Dict[str, Expr]) -> Expr:
    expr = _unwrap_cast(expr)
    if isinstance(expr, VarRef) and expr.name in env:
        return env[expr.name]
    if isinstance(expr, BinaryOp):
        return BinaryOp(
            node_id=expr.node_id,
            ctype=expr.ctype,
            loc=expr.loc,
            op=expr.op,
            lhs=_subst_vars(expr.lhs, env),
            rhs=_subst_vars(expr.rhs, env),
        )
    if isinstance(expr, UnaryOp):
        return UnaryOp(
            node_id=expr.node_id,
            ctype=expr.ctype,
            loc=expr.loc,
            op=expr.op,
            operand=_subst_vars(expr.operand, env),
            is_postfix=expr.is_postfix,
        )
    return expr


def _resolve_array_qformat(expr: Expr, plan: QuantPlan) -> QFormat:
    expr = _unwrap_cast(expr)
    if isinstance(expr, ArraySubscript):
        return _resolve_array_qformat(expr.base, plan)
    if isinstance(expr, VarRef):
        return plan.get_format(expr.target_id)
    if isinstance(expr, MemberAccess):
        return plan.get_format(expr.target_id)
    return plan.get_format(expr.node_id)


def _resolve_expr_qformat(expr: Expr, plan: QuantPlan) -> QFormat:
    expr = _unwrap_cast(expr)
    if isinstance(expr, ArraySubscript):
        return _resolve_array_qformat(expr.base, plan)
    if isinstance(expr, VarRef):
        return plan.get_format(expr.target_id)
    if isinstance(expr, MemberAccess):
        return plan.get_format(expr.target_id)
    return plan.get_format(expr.node_id)


def _match_indexed_ptr(expr: Expr, ind_var: str) -> Optional[Tuple[Expr, bool]]:
    """Match arr[i], arr[base + i], arr[i + base], or arr[base - i].
    Returns (pointer_expr, is_reverse)."""
    e = _unwrap_cast(expr)
    if not isinstance(e, ArraySubscript):
        return None
    base = _unwrap_cast(e.base)
    if _expr_references_var(base, ind_var):
        return None
    idx = _unwrap_cast(e.index)

    # arr[i]
    if isinstance(idx, VarRef) and idx.name == ind_var:
        return base, False

    # arr[base_idx + i] or arr[i + base_idx] or arr[base_idx - i]
    if isinstance(idx, BinaryOp):
        lhs = _unwrap_cast(idx.lhs)
        rhs = _unwrap_cast(idx.rhs)
        if idx.op == "+":
            if isinstance(rhs, VarRef) and rhs.name == ind_var and not _expr_references_var(lhs, ind_var):
                ptr = UnaryOp(
                    node_id=e.node_id + "_ptr",
                    ctype=CType(base=e.ctype.base, struct_name=e.ctype.struct_name, ptr_depth=1, is_const=e.ctype.is_const),
                    loc=e.loc,
                    op="&",
                    operand=ArraySubscript(node_id=e.node_id + "_sub", ctype=e.ctype, loc=e.loc, base=base, index=lhs),
                )
                return ptr, False
            if isinstance(lhs, VarRef) and lhs.name == ind_var and not _expr_references_var(rhs, ind_var):
                ptr = UnaryOp(
                    node_id=e.node_id + "_ptr",
                    ctype=CType(base=e.ctype.base, struct_name=e.ctype.struct_name, ptr_depth=1, is_const=e.ctype.is_const),
                    loc=e.loc,
                    op="&",
                    operand=ArraySubscript(node_id=e.node_id + "_sub", ctype=e.ctype, loc=e.loc, base=base, index=rhs),
                )
                return ptr, False
        if idx.op == "-":
            if isinstance(rhs, VarRef) and rhs.name == ind_var and not _expr_references_var(lhs, ind_var):
                ptr = UnaryOp(
                    node_id=e.node_id + "_ptr",
                    ctype=CType(base=e.ctype.base, struct_name=e.ctype.struct_name, ptr_depth=1, is_const=e.ctype.is_const),
                    loc=e.loc,
                    op="&",
                    operand=ArraySubscript(node_id=e.node_id + "_sub", ctype=e.ctype, loc=e.loc, base=base, index=lhs),
                )
                return ptr, True

    return None


class SimdPattern:
    name: str = "base"

    def match_block(
        self,
        func_name: str,
        stmt: ForStmt,
        ind_var: str,
        count_expr: Expr,
        body_stmts: List[Stmt],
        plan: QuantPlan,
    ) -> Optional[SimdLoopStmt]:
        if len(body_stmts) == 1 and isinstance(body_stmts[0], ExprStmt):
            return self.match(func_name, stmt, ind_var, count_expr, body_stmts[0].expr, plan)
        return None

    def match(
        self,
        func_name: str,
        stmt: ForStmt,
        ind_var: str,
        count_expr: Expr,
        body_expr: Expr,
        plan: QuantPlan,
    ) -> Optional[SimdLoopStmt]:
        raise NotImplementedError


class DotPattern(SimdPattern):
    name = "dot"

    def match(
        self,
        func_name: str,
        stmt: ForStmt,
        ind_var: str,
        count_expr: Expr,
        body_expr: Expr,
        plan: QuantPlan,
    ) -> Optional[SimdLoopStmt]:
        if not isinstance(body_expr, BinaryOp):
            return None
        acc_var: Optional[VarRef] = None
        mul_expr: Optional[Expr] = None
        if body_expr.op == "+=" and isinstance(body_expr.lhs, VarRef) and body_expr.lhs.ctype.is_float_scalar:
            acc_var = body_expr.lhs
            mul_expr = _unwrap_cast(body_expr.rhs)
        elif body_expr.op == "=" and isinstance(body_expr.lhs, VarRef) and body_expr.lhs.ctype.is_float_scalar:
            rhs = _unwrap_cast(body_expr.rhs)
            if isinstance(rhs, BinaryOp) and rhs.op == "+":
                if isinstance(_unwrap_cast(rhs.lhs), VarRef) and _unwrap_cast(rhs.lhs).name == body_expr.lhs.name:
                    acc_var = body_expr.lhs
                    mul_expr = _unwrap_cast(rhs.rhs)
                elif isinstance(_unwrap_cast(rhs.rhs), VarRef) and _unwrap_cast(rhs.rhs).name == body_expr.lhs.name:
                    acc_var = body_expr.lhs
                    mul_expr = _unwrap_cast(rhs.lhs)
        if acc_var is None or not isinstance(mul_expr, BinaryOp) or mul_expr.op != "*":
            return None

        ma = _match_indexed_ptr(mul_expr.lhs, ind_var)
        mb = _match_indexed_ptr(mul_expr.rhs, ind_var)
        if ma is None or mb is None:
            return None
        ptr_a, rev_a = ma
        ptr_b, rev_b = mb
        if rev_a and rev_b:
            return None
        if rev_a:
            pattern = "dot_rev"
        elif rev_b:
            ptr_a, ptr_b = ptr_b, ptr_a
            mul_expr_lhs, mul_expr_rhs = mul_expr.rhs, mul_expr.lhs
            pattern = "dot_rev"
            a_q = _resolve_array_qformat(mul_expr_lhs, plan)
            b_q = _resolve_array_qformat(mul_expr_rhs, plan)
        else:
            pattern = "dot"
            a_q = _resolve_array_qformat(mul_expr.lhs, plan)
            b_q = _resolve_array_qformat(mul_expr.rhs, plan)

        if rev_a or not rev_b:
            a_q = _resolve_array_qformat(mul_expr.lhs, plan)
            b_q = _resolve_array_qformat(mul_expr.rhs, plan)

        if a_q.bits not in (16, 32) or a_q.bits != b_q.bits:
            return None
        acc_q = plan.get_format(acc_var.target_id)
        return SimdLoopStmt(
            loc=stmt.loc,
            pattern=pattern,
            func_name=func_name,
            count_expr=count_expr,
            acc_var=acc_var,
            in_a=ptr_a,
            in_b=ptr_b,
            a_q=a_q,
            b_q=b_q,
            acc_q=acc_q,
        )


class VaxpyPattern(SimdPattern):
    name = "vaxpy"

    def match(
        self,
        func_name: str,
        stmt: ForStmt,
        ind_var: str,
        count_expr: Expr,
        body_expr: Expr,
        plan: QuantPlan,
    ) -> Optional[SimdLoopStmt]:
        if not isinstance(body_expr, BinaryOp):
            return None
        out_sub: Optional[Expr] = None
        mul_expr: Optional[Expr] = None
        if body_expr.op == "+=":
            out_sub = body_expr.lhs
            mul_expr = _unwrap_cast(body_expr.rhs)
        elif body_expr.op == "=":
            rhs = _unwrap_cast(body_expr.rhs)
            if isinstance(rhs, BinaryOp) and rhs.op == "+":
                out_sub = body_expr.lhs
                out_match = _match_indexed_ptr(out_sub, ind_var)
                if out_match is None or out_match[1]:
                    return None
                # Check if lhs or rhs of + matches out[i]
                l_match = _match_indexed_ptr(rhs.lhs, ind_var)
                r_match = _match_indexed_ptr(rhs.rhs, ind_var)
                if l_match is not None and not l_match[1] and _same_base(out_sub, rhs.lhs):
                    mul_expr = _unwrap_cast(rhs.rhs)
                elif r_match is not None and not r_match[1] and _same_base(out_sub, rhs.rhs):
                    mul_expr = _unwrap_cast(rhs.lhs)
        if out_sub is None or not isinstance(mul_expr, BinaryOp) or mul_expr.op != "*":
            return None

        mo = _match_indexed_ptr(out_sub, ind_var)
        if mo is None or mo[1]:
            return None
        out_ptr = mo[0]

        ml = _match_indexed_ptr(mul_expr.lhs, ind_var)
        mr = _match_indexed_ptr(mul_expr.rhs, ind_var)
        if ml is not None and not ml[1] and not _expr_references_var(mul_expr.rhs, ind_var):
            in_ptr, in_node, gain_node = ml[0], mul_expr.lhs, mul_expr.rhs
        elif mr is not None and not mr[1] and not _expr_references_var(mul_expr.lhs, ind_var):
            in_ptr, in_node, gain_node = mr[0], mul_expr.rhs, mul_expr.lhs
        else:
            return None

        out_q = _resolve_array_qformat(out_sub, plan)
        in_q = _resolve_array_qformat(in_node, plan)
        gain_q = _resolve_expr_qformat(gain_node, plan)
        if out_q.bits not in (16, 32) or out_q.bits != in_q.bits:
            return None
        return SimdLoopStmt(
            loc=stmt.loc,
            pattern="vaxpy",
            func_name=func_name,
            count_expr=count_expr,
            out_buf=out_ptr,
            in_a=in_ptr,
            scalar_gain=gain_node,
            out_q=out_q,
            a_q=in_q,
            gain_q=gain_q,
        )


def _same_base(e1: Expr, e2: Expr) -> bool:
    u1, u2 = _unwrap_cast(e1), _unwrap_cast(e2)
    if not isinstance(u1, ArraySubscript) or not isinstance(u2, ArraySubscript):
        return False
    b1, b2 = _unwrap_cast(u1.base), _unwrap_cast(u2.base)
    if isinstance(b1, VarRef) and isinstance(b2, VarRef):
        return b1.target_id == b2.target_id
    if isinstance(b1, MemberAccess) and isinstance(b2, MemberAccess):
        return b1.target_id == b2.target_id
    return False


class VscalePattern(SimdPattern):
    name = "vscale"

    def match(
        self,
        func_name: str,
        stmt: ForStmt,
        ind_var: str,
        count_expr: Expr,
        body_expr: Expr,
        plan: QuantPlan,
    ) -> Optional[SimdLoopStmt]:
        if not isinstance(body_expr, BinaryOp) or body_expr.op != "=":
            return None
        mo = _match_indexed_ptr(body_expr.lhs, ind_var)
        if mo is None or mo[1]:
            return None
        rhs = _unwrap_cast(body_expr.rhs)
        if not isinstance(rhs, BinaryOp) or rhs.op != "*":
            return None

        ml = _match_indexed_ptr(rhs.lhs, ind_var)
        mr = _match_indexed_ptr(rhs.rhs, ind_var)
        if ml is not None and not ml[1] and not _expr_references_var(rhs.rhs, ind_var):
            in_ptr, in_node, gain_node = ml[0], rhs.lhs, rhs.rhs
        elif mr is not None and not mr[1] and not _expr_references_var(rhs.lhs, ind_var):
            in_ptr, in_node, gain_node = mr[0], rhs.rhs, rhs.lhs
        else:
            return None

        out_q = _resolve_array_qformat(body_expr.lhs, plan)
        in_q = _resolve_array_qformat(in_node, plan)
        gain_q = _resolve_expr_qformat(gain_node, plan)
        if out_q.bits not in (16, 32) or out_q.bits != in_q.bits:
            return None
        return SimdLoopStmt(
            loc=stmt.loc,
            pattern="vscale",
            func_name=func_name,
            count_expr=count_expr,
            out_buf=mo[0],
            in_a=in_ptr,
            scalar_gain=gain_node,
            out_q=out_q,
            a_q=in_q,
            gain_q=gain_q,
        )


class VbinaryPattern(SimdPattern):
    name = "vbinary"

    def match(
        self,
        func_name: str,
        stmt: ForStmt,
        ind_var: str,
        count_expr: Expr,
        body_expr: Expr,
        plan: QuantPlan,
    ) -> Optional[SimdLoopStmt]:
        if not isinstance(body_expr, BinaryOp) or body_expr.op != "=":
            return None
        mo = _match_indexed_ptr(body_expr.lhs, ind_var)
        if mo is None or mo[1]:
            return None
        rhs = _unwrap_cast(body_expr.rhs)
        if not isinstance(rhs, BinaryOp) or rhs.op not in ("+", "-", "*"):
            return None
        ma = _match_indexed_ptr(rhs.lhs, ind_var)
        mb = _match_indexed_ptr(rhs.rhs, ind_var)
        if ma is None or mb is None or ma[1] or mb[1]:
            return None

        out_q = _resolve_array_qformat(body_expr.lhs, plan)
        a_q = _resolve_array_qformat(rhs.lhs, plan)
        b_q = _resolve_array_qformat(rhs.rhs, plan)
        if out_q.bits not in (16, 32) or out_q.bits != a_q.bits or out_q.bits != b_q.bits:
            return None

        pat = {"+": "vadd", "-": "vsub", "*": "vmul"}[rhs.op]
        return SimdLoopStmt(
            loc=stmt.loc,
            pattern=pat,
            func_name=func_name,
            count_expr=count_expr,
            out_buf=mo[0],
            in_a=ma[0],
            in_b=mb[0],
            out_q=out_q,
            a_q=a_q,
            b_q=b_q,
        )


class VclampPattern(SimdPattern):
    name = "vclamp"

    def match(
        self,
        func_name: str,
        stmt: ForStmt,
        ind_var: str,
        count_expr: Expr,
        body_expr: Expr,
        plan: QuantPlan,
    ) -> Optional[SimdLoopStmt]:
        if not isinstance(body_expr, BinaryOp) or body_expr.op != "=":
            return None
        mo = _match_indexed_ptr(body_expr.lhs, ind_var)
        if mo is None or mo[1]:
            return None
        rhs = _unwrap_cast(body_expr.rhs)
        if not isinstance(rhs, CallExpr) or rhs.callee not in ("fminf", "fmin", "fmaxf", "fmax"):
            return None
        if len(rhs.args) != 2:
            return None

        inner_call: Optional[CallExpr] = None
        outer_bound: Optional[Expr] = None
        outer_is_min = rhs.callee in ("fminf", "fmin")
        a0, a1 = _unwrap_cast(rhs.args[0]), _unwrap_cast(rhs.args[1])
        if isinstance(a0, CallExpr) and a0.callee in ("fminf", "fmin", "fmaxf", "fmax"):
            inner_call, outer_bound = a0, rhs.args[1]
        elif isinstance(a1, CallExpr) and a1.callee in ("fminf", "fmin", "fmaxf", "fmax"):
            inner_call, outer_bound = a1, rhs.args[0]
        if inner_call is None or len(inner_call.args) != 2:
            return None
        inner_is_min = inner_call.callee in ("fminf", "fmin")
        if inner_is_min == outer_is_min:
            return None

        ia0, ia1 = _unwrap_cast(inner_call.args[0]), _unwrap_cast(inner_call.args[1])
        mi0 = _match_indexed_ptr(ia0, ind_var)
        mi1 = _match_indexed_ptr(ia1, ind_var)
        if mi0 is not None and not mi0[1] and not _expr_references_var(ia1, ind_var):
            in_ptr, in_node, inner_bound = mi0[0], ia0, inner_call.args[1]
        elif mi1 is not None and not mi1[1] and not _expr_references_var(ia0, ind_var):
            in_ptr, in_node, inner_bound = mi1[0], ia1, inner_call.args[0]
        else:
            return None

        if outer_bound is None or _expr_references_var(outer_bound, ind_var):
            return None

        if outer_is_min:
            lo_expr, hi_expr = inner_bound, outer_bound
        else:
            lo_expr, hi_expr = outer_bound, inner_bound

        out_q = _resolve_array_qformat(body_expr.lhs, plan)
        in_q = _resolve_array_qformat(in_node, plan)
        if out_q.bits not in (16, 32) or out_q.bits != in_q.bits:
            return None
        return SimdLoopStmt(
            loc=stmt.loc,
            pattern="vclamp",
            func_name=func_name,
            count_expr=count_expr,
            out_buf=mo[0],
            in_a=in_ptr,
            clamp_lo=lo_expr,
            clamp_hi=hi_expr,
            out_q=out_q,
            a_q=in_q,
        )


def _match_mul_pair(expr: Expr) -> Optional[Tuple[Expr, Expr]]:
    e = _unwrap_cast(expr)
    if isinstance(e, BinaryOp) and e.op == "*":
        return _unwrap_cast(e.lhs), _unwrap_cast(e.rhs)
    return None


def _expr_key(expr: Expr, ind_var: str) -> Optional[Tuple[str, str]]:
    """Return (array_target_id, repr_key) if expr is an indexed array read arr[... + ind_var]."""
    m = _match_indexed_ptr(expr, ind_var)
    if m is None or m[1]:
        return None
    u = _unwrap_cast(expr)
    if not isinstance(u, ArraySubscript):
        return None
    base = _unwrap_cast(u.base)
    if isinstance(base, VarRef):
        tid = base.target_id
    elif isinstance(base, MemberAccess):
        tid = base.target_id
    else:
        tid = base.node_id
    # Distinguish re[i + k] vs re[i + half + k] via index string
    return tid, _idx_sig(_unwrap_cast(u.index))


def _idx_sig(expr: Expr) -> str:
    if isinstance(expr, VarRef):
        return expr.name
    if isinstance(expr, IntLit):
        return str(expr.value)
    if isinstance(expr, BinaryOp):
        return f"({_idx_sig(_unwrap_cast(expr.lhs))}{expr.op}{_idx_sig(_unwrap_cast(expr.rhs))})"
    if isinstance(expr, MemberAccess):
        return f"{_idx_sig(_unwrap_cast(expr.base))}.{expr.member}"
    return expr.node_id


class ButterflyPattern(SimdPattern):
    """Matches canonical Radix-2 Cooley-Tukey FFT butterfly inner loop."""

    name = "butterfly"

    def match_block(
        self,
        func_name: str,
        stmt: ForStmt,
        ind_var: str,
        count_expr: Expr,
        body_stmts: List[Stmt],
        plan: QuantPlan,
    ) -> Optional[SimdLoopStmt]:
        if len(body_stmts) < 4:
            return None

        env: Dict[str, Expr] = {}
        assigns: List[BinaryOp] = []
        for s in body_stmts:
            if isinstance(s, VarDeclStmt) and s.init is not None:
                env[s.name] = _subst_vars(s.init, env)
            elif isinstance(s, ExprStmt) and isinstance(s.expr, BinaryOp) and s.expr.op == "=":
                assigns.append(s.expr)
            else:
                return None

        if len(assigns) != 4:
            return None

        # Classify the 4 array writes into two '+' (re1, im1) and two '-' (re2, im2)
        plus_writes: List[Tuple[Expr, Expr, Expr, Expr]] = []  # (lhs, ptr, lhs_read, add_term)
        minus_writes: List[Tuple[Expr, Expr, Expr, Expr]] = []
        for a in assigns:
            m_lhs = _match_indexed_ptr(a.lhs, ind_var)
            if m_lhs is None or m_lhs[1]:
                return None
            rhs = _subst_vars(a.rhs, env)
            if not isinstance(rhs, BinaryOp) or rhs.op not in ("+", "-"):
                return None
            r_left = _unwrap_cast(rhs.lhs)
            r_right = _unwrap_cast(rhs.rhs)
            k_lhs = _expr_key(a.lhs, ind_var)
            if k_lhs is None:
                return None
            if rhs.op == "+":
                if _expr_key(r_left, ind_var) == k_lhs:
                    plus_writes.append((a.lhs, m_lhs[0], r_left, r_right))
                elif _expr_key(r_right, ind_var) == k_lhs:
                    plus_writes.append((a.lhs, m_lhs[0], r_right, r_left))
                else:
                    return None
            else:
                # Minus: must be r1 - tr (same base as one of the plus writes, not a[i+half+k] - tr)
                minus_writes.append((a.lhs, m_lhs[0], r_left, r_right))

        if len(plus_writes) != 2 or len(minus_writes) != 2:
            return None

        # Pair each minus write with the matching plus write sharing r1/i1 and tr/ti
        re1_info = plus_writes[0]
        im1_info = plus_writes[1]
        k_r1 = _expr_key(re1_info[0], ind_var)
        k_i1 = _expr_key(im1_info[0], ind_var)
        re2_info = None
        im2_info = None
        for mw in minus_writes:
            kr = _expr_key(mw[2], ind_var)
            if kr == k_r1 and re2_info is None:
                re2_info = mw
            elif kr == k_i1 and im2_info is None:
                im2_info = mw
        if re2_info is None or im2_info is None:
            return None

        # Verify tr = wr * r2 - wi * i2 and ti = wr * i2 + wi * r2
        tr_expr = _unwrap_cast(re1_info[3])
        ti_expr = _unwrap_cast(im1_info[3])
        if not isinstance(tr_expr, BinaryOp) or tr_expr.op != "-":
            return None
        if not isinstance(ti_expr, BinaryOp) or ti_expr.op != "+":
            return None

        tr_p1 = _match_mul_pair(tr_expr.lhs)
        tr_p2 = _match_mul_pair(tr_expr.rhs)
        ti_p1 = _match_mul_pair(ti_expr.lhs)
        ti_p2 = _match_mul_pair(ti_expr.rhs)
        if not (tr_p1 and tr_p2 and ti_p1 and ti_p2):
            return None

        k_r2 = _expr_key(re2_info[0], ind_var)
        k_i2 = _expr_key(im2_info[0], ind_var)
        if k_r2 is None or k_i2 is None:
            return None

        def _extract_tw(pair: Tuple[Expr, Expr], expected_key: Tuple[str, str]) -> Optional[Expr]:
            if _expr_key(pair[0], ind_var) == expected_key:
                return pair[1]
            if _expr_key(pair[1], ind_var) == expected_key:
                return pair[0]
            return None

        wr_expr = _extract_tw(tr_p1, k_r2)
        wi_expr = _extract_tw(tr_p2, k_i2)
        if wr_expr is None or wi_expr is None:
            return None

        # Check ti_expr has wr*i2 + wi*r2 (in either order)
        ti_wr = _extract_tw(ti_p1, k_i2)
        ti_wi = _extract_tw(ti_p2, k_r2)
        if ti_wr is None or ti_wi is None:
            ti_wr = _extract_tw(ti_p2, k_i2)
            ti_wi = _extract_tw(ti_p1, k_r2)
        if ti_wr is None or ti_wi is None:
            return None

        k_wr = _expr_key(wr_expr, ind_var)
        k_wi = _expr_key(wi_expr, ind_var)
        if k_wr is None or k_wi is None or _expr_key(ti_wr, ind_var) != k_wr or _expr_key(ti_wi, ind_var) != k_wi:
            return None

        m_wr = _match_indexed_ptr(wr_expr, ind_var)
        m_wi = _match_indexed_ptr(wi_expr, ind_var)
        if m_wr is None or m_wi is None or m_wr[1] or m_wi[1]:
            return None

        re1_q = _resolve_array_qformat(re1_info[0], plan)
        im1_q = _resolve_array_qformat(im1_info[0], plan)
        re2_q = _resolve_array_qformat(re2_info[0], plan)
        im2_q = _resolve_array_qformat(im2_info[0], plan)
        wr_q = _resolve_array_qformat(wr_expr, plan)
        wi_q = _resolve_array_qformat(wi_expr, plan)

        if not (re1_q.bits == im1_q.bits == re2_q.bits == im2_q.bits == 32):
            return None
        if not (re1_q.frac == im1_q.frac == re2_q.frac == im2_q.frac):
            return None
        if wr_q.bits not in (16, 32) or wr_q.bits != wi_q.bits or wr_q.frac != wi_q.frac:
            return None

        return SimdLoopStmt(
            loc=stmt.loc,
            pattern="butterfly",
            func_name=func_name,
            count_expr=count_expr,
            in_a=re1_info[1],
            im_a=im1_info[1],
            in_b=re2_info[1],
            im_b=im2_info[1],
            tw_re=m_wr[0],
            tw_im=m_wi[0],
            a_q=re1_q,
            tw_q=wr_q,
        )


class SimdPatternRegistry:
    def __init__(self) -> None:
        self._patterns: List[SimdPattern] = []

    def register(self, pattern: SimdPattern) -> None:
        self._patterns.append(pattern)

    def match_all(
        self,
        func_name: str,
        stmt: ForStmt,
        plan: QuantPlan,
    ) -> Optional[SimdLoopStmt]:
        parsed = _match_canonical_for(stmt)
        if parsed is None:
            return None
        ind_var, count_expr, body_stmts = parsed
        for pat in self._patterns:
            res = pat.match_block(func_name, stmt, ind_var, count_expr, body_stmts, plan)
            if res is not None:
                return res
        return None


DEFAULT_SIMD_PATTERN_REGISTRY = SimdPatternRegistry()
DEFAULT_SIMD_PATTERN_REGISTRY.register(ButterflyPattern())
DEFAULT_SIMD_PATTERN_REGISTRY.register(DotPattern())
DEFAULT_SIMD_PATTERN_REGISTRY.register(VaxpyPattern())
DEFAULT_SIMD_PATTERN_REGISTRY.register(VscalePattern())
DEFAULT_SIMD_PATTERN_REGISTRY.register(VbinaryPattern())
DEFAULT_SIMD_PATTERN_REGISTRY.register(VclampPattern())


def vectorize_project(
    project: ProjectIR,
    plan: QuantPlan,
    registry: Optional[SimdPatternRegistry] = None,
) -> Tuple[ProjectIR, VectorizeReport]:
    """Rewrite canonical audio DSP loops into SimdLoopStmt nodes."""
    reg = registry or DEFAULT_SIMD_PATTERN_REGISTRY
    cloned = copy.deepcopy(project)
    report = VectorizeReport()

    def rewrite_stmt(fn_name: str, stmt: Stmt) -> Stmt:
        if isinstance(stmt, BlockStmt):
            stmt.stmts = [rewrite_stmt(fn_name, s) for s in stmt.stmts]
            return stmt
        if isinstance(stmt, IfStmt):
            stmt.then_branch = rewrite_stmt(fn_name, stmt.then_branch)
            if stmt.else_branch is not None:
                stmt.else_branch = rewrite_stmt(fn_name, stmt.else_branch)
            return stmt
        if isinstance(stmt, WhileStmt):
            stmt.body = rewrite_stmt(fn_name, stmt.body)
            return stmt
        if isinstance(stmt, ForStmt):
            simd = reg.match_all(fn_name, stmt, plan)
            if simd is not None:
                bits = (simd.out_q or simd.a_q or QFormat(32, 24)).bits
                report.vectorized_loops.append(
                    VectorizedLoopInfo(
                        func_name=fn_name,
                        pattern=simd.pattern,
                        bits=bits,
                        line=stmt.loc.line,
                        file=stmt.loc.file,
                    )
                )
                return simd
            stmt.body = rewrite_stmt(fn_name, stmt.body)
            return stmt
        return stmt

    for fn in cloned.functions.values():
        if fn.body is not None:
            fn.body = rewrite_stmt(fn.name, fn.body)  # type: ignore[assignment]

    return cloned, report
