from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Set, Tuple

from ff_cvter.ir.nodes import (
    ArraySubscript,
    BinaryOp,
    BlockStmt,
    CallExpr,
    CaseStmt,
    CastExpr,
    CompoundLiteralExpr,
    DefaultStmt,
    DoWhileStmt,
    Expr,
    ExprStmt,
    ForStmt,
    FunctionDef,
    IfStmt,
    MemberAccess,
    ProjectIR,
    ReturnStmt,
    SizeofExpr,
    Stmt,
    SwitchStmt,
    TernaryOp,
    UnaryOp,
    VarDeclStmt,
    VarRef,
    WhileStmt,
)
from ff_cvter.ir.types import CType, QFormat
from ff_cvter.profiler.instrument import ProfileData
from ff_cvter.quantizer.policies import DEFAULT_POLICY_REGISTRY, QuantPolicy, SymbolContext

_MATH_FUNCS = {
    "fabsf",
    "fabs",
    "fmaxf",
    "fmax",
    "fminf",
    "fmin",
    "sqrtf",
    "sqrt",
    "logf",
    "log",
    "log10f",
    "log10",
    "log2f",
    "log2",
    "expf",
    "exp",
    "exp2f",
    "exp2",
    "powf",
    "pow",
    "sinf",
    "sin",
    "cosf",
    "cos",
    "tanhf",
    "tanh",
}


@dataclass
class QuantPlan:
    policy_name: str
    formats: Dict[str, QFormat] = field(default_factory=dict)  # ValueId -> QFormat
    return_formats: Dict[str, QFormat] = field(default_factory=dict)  # func_name -> QFormat
    roles: Dict[str, str] = field(default_factory=dict)
    equiv_groups: Dict[str, str] = field(default_factory=dict)  # symbol_id -> rep_id
    overrides: Dict[str, str] = field(default_factory=dict)

    def get_format(self, value_id: str, fallback: Optional[QFormat] = None) -> QFormat:
        if value_id in self.formats:
            return self.formats[value_id]
        rep = self.equiv_groups.get(value_id)
        if rep and rep in self.formats:
            return self.formats[rep]
        if fallback is not None:
            return fallback
        return QFormat(32, 24)

    def to_dict(self) -> Dict[str, object]:
        return {
            "policy": self.policy_name,
            "symbols": {k: str(v) for k, v in sorted(self.formats.items())},
            "returns": {k: str(v) for k, v in sorted(self.return_formats.items())},
            "roles": dict(sorted(self.roles.items())),
        }


class _UnionFind:
    def __init__(self) -> None:
        self.parent: Dict[str, str] = {}

    def find(self, x: str) -> str:
        if x not in self.parent:
            self.parent[x] = x
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: str, b: str) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            # Prefer deterministic canonical representative
            if rb < ra:
                ra, rb = rb, ra
            self.parent[rb] = ra


def _root_ptr_symbol(expr: Expr) -> Optional[str]:
    if isinstance(expr, VarRef):
        return expr.target_id
    if isinstance(expr, MemberAccess):
        return expr.target_id
    if isinstance(expr, CastExpr):
        return _root_ptr_symbol(expr.operand)
    if isinstance(expr, UnaryOp) and expr.op in ("&", "++", "--", "*"):
        return _root_ptr_symbol(expr.operand)
    if isinstance(expr, BinaryOp) and expr.op in ("+", "-"):
        if expr.lhs.ctype.is_float_ptr:
            return _root_ptr_symbol(expr.lhs)
        if expr.rhs.ctype.is_float_ptr:
            return _root_ptr_symbol(expr.rhs)
    return None


def _walk_stmt_exprs(stmt: Stmt, accumulators: Set[str], math_vars: Set[str], in_loop: bool = False) -> None:
    if isinstance(stmt, BlockStmt):
        for s in stmt.stmts:
            _walk_stmt_exprs(s, accumulators, math_vars, in_loop)
    elif isinstance(stmt, VarDeclStmt):
        if stmt.init is not None:
            if _expr_uses_math(stmt.init):
                math_vars.add(stmt.var_id)
            _walk_expr(stmt.init, accumulators, math_vars, in_loop)
    elif isinstance(stmt, ExprStmt):
        _walk_expr(stmt.expr, accumulators, math_vars, in_loop)
    elif isinstance(stmt, IfStmt):
        _walk_expr(stmt.cond, accumulators, math_vars, in_loop)
        _walk_stmt_exprs(stmt.then_branch, accumulators, math_vars, in_loop)
        if stmt.else_branch is not None:
            _walk_stmt_exprs(stmt.else_branch, accumulators, math_vars, in_loop)
    elif isinstance(stmt, ForStmt):
        if stmt.init is not None:
            _walk_stmt_exprs(stmt.init, accumulators, math_vars, in_loop)
        if stmt.cond is not None:
            _walk_expr(stmt.cond, accumulators, math_vars, True)
        if stmt.inc is not None:
            _walk_expr(stmt.inc, accumulators, math_vars, True)
        _walk_stmt_exprs(stmt.body, accumulators, math_vars, True)
    elif isinstance(stmt, WhileStmt):
        _walk_expr(stmt.cond, accumulators, math_vars, True)
        _walk_stmt_exprs(stmt.body, accumulators, math_vars, True)
    elif isinstance(stmt, DoWhileStmt):
        _walk_stmt_exprs(stmt.body, accumulators, math_vars, True)
        _walk_expr(stmt.cond, accumulators, math_vars, True)
    elif isinstance(stmt, SwitchStmt):
        _walk_expr(stmt.cond, accumulators, math_vars, in_loop)
        _walk_stmt_exprs(stmt.body, accumulators, math_vars, in_loop)
    elif isinstance(stmt, CaseStmt):
        _walk_expr(stmt.value, accumulators, math_vars, in_loop)
        _walk_stmt_exprs(stmt.body, accumulators, math_vars, in_loop)
    elif isinstance(stmt, DefaultStmt):
        _walk_stmt_exprs(stmt.body, accumulators, math_vars, in_loop)
    elif isinstance(stmt, ReturnStmt):
        if stmt.value is not None:
            _walk_expr(stmt.value, accumulators, math_vars, in_loop)


def _expr_uses_math(expr: Expr) -> bool:
    if isinstance(expr, CallExpr) and expr.callee in _MATH_FUNCS:
        return True
    if isinstance(expr, BinaryOp):
        return _expr_uses_math(expr.lhs) or _expr_uses_math(expr.rhs)
    if isinstance(expr, UnaryOp):
        return _expr_uses_math(expr.operand)
    if isinstance(expr, TernaryOp):
        return _expr_uses_math(expr.cond) or _expr_uses_math(expr.then_expr) or _expr_uses_math(expr.else_expr)
    if isinstance(expr, CastExpr):
        return _expr_uses_math(expr.operand)
    if isinstance(expr, CompoundLiteralExpr):
        return any(_expr_uses_math(e) for e in expr.elements)
    return False


def _walk_expr(expr: Expr, accumulators: Set[str], math_vars: Set[str], in_loop: bool) -> None:
    if isinstance(expr, BinaryOp):
        if in_loop and expr.op in ("+=", "-=") and isinstance(expr.lhs, VarRef) and expr.lhs.ctype.is_float_scalar:
            accumulators.add(expr.lhs.target_id)
        if expr.op in ("=", "+=", "-=") and isinstance(expr.lhs, VarRef) and _expr_uses_math(expr.rhs):
            math_vars.add(expr.lhs.target_id)
        _walk_expr(expr.lhs, accumulators, math_vars, in_loop)
        _walk_expr(expr.rhs, accumulators, math_vars, in_loop)
    elif isinstance(expr, UnaryOp):
        _walk_expr(expr.operand, accumulators, math_vars, in_loop)
    elif isinstance(expr, TernaryOp):
        _walk_expr(expr.cond, accumulators, math_vars, in_loop)
        _walk_expr(expr.then_expr, accumulators, math_vars, in_loop)
        _walk_expr(expr.else_expr, accumulators, math_vars, in_loop)
    elif isinstance(expr, CallExpr):
        for a in expr.args:
            _walk_expr(a, accumulators, math_vars, in_loop)
    elif isinstance(expr, CastExpr):
        _walk_expr(expr.operand, accumulators, math_vars, in_loop)
    elif isinstance(expr, ArraySubscript):
        _walk_expr(expr.base, accumulators, math_vars, in_loop)
        _walk_expr(expr.index, accumulators, math_vars, in_loop)
    elif isinstance(expr, MemberAccess):
        _walk_expr(expr.base, accumulators, math_vars, in_loop)
    elif isinstance(expr, CompoundLiteralExpr):
        for e in expr.elements:
            _walk_expr(e, accumulators, math_vars, in_loop)


def _collect_all_symbols(
    project: ProjectIR,
    uf: _UnionFind,
) -> Tuple[Dict[str, Tuple[CType, str]], Dict[str, List[str]]]:
    """Collect every float-like symbol (id -> (CType, role)) and return value exprs per function."""
    symbols: Dict[str, Tuple[CType, str]] = {}
    return_exprs: Dict[str, List[str]] = {}

    for sdef in project.structs.values():
        for fld in sdef.fields:
            if fld.ctype.is_float_like:
                role = "struct_array" if (fld.ctype.array_size is not None or fld.ctype.ptr_depth > 0) else "struct_state"
                symbols[fld.field_id] = (fld.ctype, role)

    for g in project.globals.values():
        if g.ctype.is_float_like:
            role = "coeff_const" if g.ctype.is_const else ("signal_array" if g.ctype.is_float_ptr else "local")
            symbols[g.var_id] = (g.ctype, role)

    accumulators: Set[str] = set()
    math_vars: Set[str] = set()
    for fn in project.functions.values():
        if fn.body is not None:
            _walk_stmt_exprs(fn.body, accumulators, math_vars, in_loop=False)

    def collect_stmt(fn: FunctionDef, stmt: Stmt) -> None:
        if isinstance(stmt, BlockStmt):
            for s in stmt.stmts:
                collect_stmt(fn, s)
        elif isinstance(stmt, VarDeclStmt):
            if stmt.ctype.is_float_like:
                if stmt.ctype.is_float_ptr:
                    role = "signal_array"
                elif stmt.var_id in accumulators:
                    role = "accumulator"
                elif stmt.var_id in math_vars:
                    role = "math_expr"
                else:
                    role = "local"
                symbols[stmt.var_id] = (stmt.ctype, role)
                if stmt.ctype.is_float_ptr and stmt.init is not None:
                    rhs_root = _root_ptr_symbol(stmt.init)
                    if rhs_root:
                        uf.union(stmt.var_id, rhs_root)
            if stmt.init is not None:
                collect_expr(fn, stmt.init)
        elif isinstance(stmt, ExprStmt):
            collect_expr(fn, stmt.expr)
        elif isinstance(stmt, IfStmt):
            collect_expr(fn, stmt.cond)
            collect_stmt(fn, stmt.then_branch)
            if stmt.else_branch is not None:
                collect_stmt(fn, stmt.else_branch)
        elif isinstance(stmt, ForStmt):
            if stmt.init is not None:
                collect_stmt(fn, stmt.init)
            if stmt.cond is not None:
                collect_expr(fn, stmt.cond)
            if stmt.inc is not None:
                collect_expr(fn, stmt.inc)
            collect_stmt(fn, stmt.body)
        elif isinstance(stmt, WhileStmt):
            collect_expr(fn, stmt.cond)
            collect_stmt(fn, stmt.body)
        elif isinstance(stmt, DoWhileStmt):
            collect_stmt(fn, stmt.body)
            collect_expr(fn, stmt.cond)
        elif isinstance(stmt, SwitchStmt):
            collect_expr(fn, stmt.cond)
            collect_stmt(fn, stmt.body)
        elif isinstance(stmt, CaseStmt):
            collect_expr(fn, stmt.value)
            collect_stmt(fn, stmt.body)
        elif isinstance(stmt, DefaultStmt):
            collect_stmt(fn, stmt.body)
        elif isinstance(stmt, ReturnStmt):
            if stmt.value is not None:
                collect_expr(fn, stmt.value)
                if fn.return_type.is_float_scalar:
                    return_exprs.setdefault(fn.name, []).append(stmt.value.node_id)
                    if isinstance(stmt.value, VarRef):
                        return_exprs.setdefault(fn.name, []).append(stmt.value.target_id)

    def collect_expr(fn: FunctionDef, expr: Expr) -> None:
        if expr.ctype.is_float_scalar and expr.node_id:
            if isinstance(expr, (BinaryOp, UnaryOp, TernaryOp, CallExpr)):
                symbols.setdefault(expr.node_id, (expr.ctype, "math_expr" if _expr_uses_math(expr) else "local"))
        if isinstance(expr, BinaryOp):
            if expr.op == "=" and expr.lhs.ctype.is_float_ptr:
                lroot = _root_ptr_symbol(expr.lhs)
                rroot = _root_ptr_symbol(expr.rhs)
                if lroot and rroot:
                    uf.union(lroot, rroot)
            collect_expr(fn, expr.lhs)
            collect_expr(fn, expr.rhs)
        elif isinstance(expr, UnaryOp):
            collect_expr(fn, expr.operand)
        elif isinstance(expr, TernaryOp):
            collect_expr(fn, expr.cond)
            collect_expr(fn, expr.then_expr)
            collect_expr(fn, expr.else_expr)
        elif isinstance(expr, CallExpr):
            callee = project.functions.get(expr.callee)
            if callee is not None:
                for p, arg in zip(callee.params, expr.args):
                    if p.ctype.is_float_ptr:
                        arg_root = _root_ptr_symbol(arg)
                        if arg_root:
                            uf.union(p.param_id, arg_root)
            for a in expr.args:
                collect_expr(fn, a)
        elif isinstance(expr, CastExpr):
            collect_expr(fn, expr.operand)
        elif isinstance(expr, ArraySubscript):
            collect_expr(fn, expr.base)
            collect_expr(fn, expr.index)
        elif isinstance(expr, MemberAccess):
            collect_expr(fn, expr.base)
        elif isinstance(expr, CompoundLiteralExpr):
            for e in expr.elements:
                collect_expr(fn, e)
        elif isinstance(expr, SizeofExpr) and expr.arg_expr is not None:
            collect_expr(fn, expr.arg_expr)

    for fn in project.functions.values():
        for p in fn.params:
            if p.ctype.is_float_like:
                role = "signal_array" if p.ctype.is_float_ptr else "param"
                symbols[p.param_id] = (p.ctype, role)
        if fn.body is not None:
            collect_stmt(fn, fn.body)

    return symbols, return_exprs


def allocate_qformats(
    project: ProjectIR,
    profile: ProfileData,
    policy_name: str = "audio-mixed",
    overrides: Optional[Dict[str, str]] = None,
    headroom_bits: int = 1,
    policy: Optional[QuantPolicy] = None,
) -> QuantPlan:
    """Allocate project-wide Q-formats respecting call-graph ABI consistency and user overrides."""
    active_policy = policy or DEFAULT_POLICY_REGISTRY.get(policy_name)
    uf = _UnionFind()
    symbols, return_exprs = _collect_all_symbols(project, uf)

    # Group symbols by Union-Find representative (ensures float* ABI consistency)
    groups: Dict[str, List[str]] = {}
    for sid in symbols:
        rep = uf.find(sid)
        groups.setdefault(rep, []).append(sid)

    plan = QuantPlan(
        policy_name=active_policy.name,
        overrides=dict(overrides or {}),
    )
    for sid in symbols:
        plan.equiv_groups[sid] = uf.find(sid)

    # Allocate per equivalence class
    for rep, members in groups.items():
        # Check if any member has a manual override
        override_fmt: Optional[QFormat] = None
        if overrides:
            for m in members:
                if m in overrides:
                    override_fmt = QFormat.parse(overrides[m])
                    break

        # Compute aggregate peak and highest-priority role across the group
        peak = 0.0
        chosen_ctype = symbols[rep][0]
        chosen_role = symbols[rep][1]
        role_priority = {
            "accumulator": 6,
            "struct_state": 5,
            "coeff_const": 4,
            "struct_array": 3,
            "signal_array": 2,
            "math_expr": 2,
            "param": 1,
            "local": 0,
        }
        for m in members:
            st = profile.get(m)
            if st is not None:
                peak = max(peak, st.max_abs)
            m_ctype, m_role = symbols[m]
            if role_priority.get(m_role, 0) > role_priority.get(chosen_role, 0):
                chosen_role = m_role
                chosen_ctype = m_ctype
            # If any member is const coeff and none is writable array, keep coeff_const
            if m_role == "signal_array" and chosen_role == "coeff_const":
                chosen_role = "signal_array"

        # Default peak 1.0 when a symbol wasn't reached dynamically
        if peak == 0.0:
            peak = 1.0

        if override_fmt is not None:
            qfmt = override_fmt
        else:
            qfmt = active_policy.allocate(
                SymbolContext(
                    symbol_id=rep,
                    role=chosen_role,
                    ctype=chosen_ctype,
                    peak_abs=peak,
                    headroom_bits=headroom_bits,
                )
            )

        for m in members:
            plan.formats[m] = qfmt
            plan.roles[m] = symbols[m][1]

    # Allocate function return QFormats
    for fname, fn in project.functions.items():
        if not fn.return_type.is_float_scalar:
            continue
        ret_key = f"{fname}::__return"
        if overrides and ret_key in overrides:
            plan.return_formats[fname] = QFormat.parse(overrides[ret_key])
            continue
        peak = 0.0
        for eid in return_exprs.get(fname, []):
            st = profile.get(eid)
            if st is not None:
                peak = max(peak, st.max_abs)
        if peak == 0.0:
            peak = 1.0
        plan.return_formats[fname] = active_policy.allocate(
            SymbolContext(
                symbol_id=ret_key,
                role="return",
                ctype=fn.return_type,
                peak_abs=peak,
                headroom_bits=headroom_bits,
            )
        )

    return plan


def refine_quant_plan(
    plan: QuantPlan,
    overflow_count: int,
    sqnr_db: float,
    min_sqnr_db: float,
) -> Tuple[QuantPlan, str]:
    """Closed-loop QFormat adjustment: add headroom on overflow, widen 16->32 on low SQNR."""
    new_formats = dict(plan.formats)
    new_returns = dict(plan.return_formats)
    action = "none"

    if overflow_count > 0:
        for sid, q in new_formats.items():
            if sid in plan.overrides or plan.roles.get(sid) == "coeff_const":
                continue
            new_formats[sid] = QFormat(bits=q.bits, frac=max(-8, q.frac - 1), signed=q.signed)
        for fn, q in new_returns.items():
            if f"{fn}::__return" not in plan.overrides:
                new_returns[fn] = QFormat(bits=q.bits, frac=max(-8, q.frac - 1), signed=q.signed)
        action = "reduced_frac_for_headroom"
    elif sqnr_db < min_sqnr_db:
        promoted = False
        for sid, q in new_formats.items():
            if sid in plan.overrides:
                continue
            if q.bits == 16:
                new_formats[sid] = QFormat(bits=32, frac=q.frac + 16, signed=q.signed)
                promoted = True
        action = "promoted_16_to_32_bits" if promoted else "increased_frac_precision"
        if not promoted:
            for sid, q in new_formats.items():
                if sid in plan.overrides or plan.roles.get(sid) == "coeff_const":
                    continue
                if q.frac < q.bits - 2:
                    new_formats[sid] = QFormat(bits=q.bits, frac=q.frac + 1, signed=q.signed)

    return (
        QuantPlan(
            policy_name=plan.policy_name,
            formats=new_formats,
            return_formats=new_returns,
            roles=dict(plan.roles),
            equiv_groups=dict(plan.equiv_groups),
            overrides=dict(plan.overrides),
        ),
        action,
    )
