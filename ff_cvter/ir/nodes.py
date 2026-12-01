from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Set

from ff_cvter.ir.types import CType, QFormat


@dataclass(frozen=True)
class SourceLoc:
    file: str = ""
    line: int = 0
    col: int = 0


# ---------- Expressions ----------


@dataclass
class Expr:
    node_id: str
    ctype: CType
    loc: SourceLoc = field(default_factory=SourceLoc)


@dataclass
class FloatLit(Expr):
    value: float = 0.0


@dataclass
class IntLit(Expr):
    value: int = 0


@dataclass
class VarRef(Expr):
    name: str = ""
    target_id: str = ""  # Canonical ValueId of the variable/param/global


@dataclass
class MemberAccess(Expr):
    base: Expr = field(default_factory=lambda: Expr("", CType("void")))
    member: str = ""
    is_arrow: bool = False
    struct_name: str = ""
    target_id: str = ""  # Canonical StructName::field


@dataclass
class ArraySubscript(Expr):
    base: Expr = field(default_factory=lambda: Expr("", CType("void")))
    index: Expr = field(default_factory=lambda: Expr("", CType("int")))


@dataclass
class UnaryOp(Expr):
    op: str = ""  # "-", "+", "!", "~", "++", "--", "&", "*"
    operand: Expr = field(default_factory=lambda: Expr("", CType("void")))
    is_postfix: bool = False


@dataclass
class BinaryOp(Expr):
    op: str = ""  # +, -, *, /, %, =, +=, -=, *=, /=, <, <=, >, >=, ==, !=, &&, ||, <<, >>, &, |
    lhs: Expr = field(default_factory=lambda: Expr("", CType("void")))
    rhs: Expr = field(default_factory=lambda: Expr("", CType("void")))


@dataclass
class TernaryOp(Expr):
    cond: Expr = field(default_factory=lambda: Expr("", CType("int")))
    then_expr: Expr = field(default_factory=lambda: Expr("", CType("void")))
    else_expr: Expr = field(default_factory=lambda: Expr("", CType("void")))


@dataclass
class CallExpr(Expr):
    callee: str = ""
    args: List[Expr] = field(default_factory=list)


@dataclass
class CastExpr(Expr):
    operand: Expr = field(default_factory=lambda: Expr("", CType("void")))
    is_implicit: bool = False


@dataclass
class InitListExpr(Expr):
    elements: List[Expr] = field(default_factory=list)


# ---------- Statements ----------


@dataclass
class Stmt:
    loc: SourceLoc = field(default_factory=SourceLoc)


@dataclass
class BlockStmt(Stmt):
    stmts: List[Stmt] = field(default_factory=list)


@dataclass
class VarDeclStmt(Stmt):
    name: str = ""
    var_id: str = ""
    ctype: CType = field(default_factory=lambda: CType("int"))
    init: Optional[Expr] = None


@dataclass
class ExprStmt(Stmt):
    expr: Expr = field(default_factory=lambda: Expr("", CType("void")))


@dataclass
class IfStmt(Stmt):
    cond: Expr = field(default_factory=lambda: Expr("", CType("int")))
    then_branch: Stmt = field(default_factory=BlockStmt)
    else_branch: Optional[Stmt] = None


@dataclass
class ForStmt(Stmt):
    init: Optional[Stmt] = None  # VarDeclStmt or ExprStmt
    cond: Optional[Expr] = None
    inc: Optional[Expr] = None
    body: Stmt = field(default_factory=BlockStmt)


@dataclass
class WhileStmt(Stmt):
    cond: Expr = field(default_factory=lambda: Expr("", CType("int")))
    body: Stmt = field(default_factory=BlockStmt)


@dataclass
class ReturnStmt(Stmt):
    value: Optional[Expr] = None


@dataclass
class BreakStmt(Stmt):
    pass


@dataclass
class ContinueStmt(Stmt):
    pass


@dataclass
class SimdLoopStmt(Stmt):
    """High-level SIMD kernel emitted by vectorization pass."""

    pattern: str = ""  # dot, dot_rev, vscale, vadd, vsub, vmul, vaxpy, vclamp, butterfly
    func_name: str = ""
    count_expr: Expr = field(default_factory=lambda: IntLit("", CType("int"), value=0))
    acc_var: Optional[VarRef] = None
    out_buf: Optional[Expr] = None
    in_a: Optional[Expr] = None
    in_b: Optional[Expr] = None
    im_a: Optional[Expr] = None
    im_b: Optional[Expr] = None
    tw_re: Optional[Expr] = None
    tw_im: Optional[Expr] = None
    scalar_gain: Optional[Expr] = None
    clamp_lo: Optional[Expr] = None
    clamp_hi: Optional[Expr] = None
    a_q: Optional[QFormat] = None
    b_q: Optional[QFormat] = None
    out_q: Optional[QFormat] = None
    tw_q: Optional[QFormat] = None
    gain_q: Optional[QFormat] = None
    acc_q: Optional[QFormat] = None


# ---------- Top-Level Declarations & Project ----------


@dataclass
class FieldDef:
    name: str
    field_id: str  # StructName::field_name
    ctype: CType
    loc: SourceLoc = field(default_factory=SourceLoc)


@dataclass
class StructDef:
    name: str
    fields: List[FieldDef] = field(default_factory=list)
    typedef_name: Optional[str] = None
    defined_in: str = ""
    loc: SourceLoc = field(default_factory=SourceLoc)

    def get_field(self, name: str) -> Optional[FieldDef]:
        for f in self.fields:
            if f.name == name:
                return f
        return None


@dataclass
class GlobalVar:
    name: str
    var_id: str  # global::name
    ctype: CType
    init: Optional[Expr] = None
    is_static: bool = False
    defined_in: str = ""
    loc: SourceLoc = field(default_factory=SourceLoc)


@dataclass
class ParamDef:
    name: str
    param_id: str  # func::param_name
    ctype: CType
    loc: SourceLoc = field(default_factory=SourceLoc)


@dataclass
class FunctionDef:
    name: str
    return_type: CType
    params: List[ParamDef] = field(default_factory=list)
    body: Optional[BlockStmt] = None
    is_static: bool = False
    declared_in: List[str] = field(default_factory=list)
    defined_in: str = ""
    loc: SourceLoc = field(default_factory=SourceLoc)

    @property
    def is_definition(self) -> bool:
        return self.body is not None


@dataclass
class HeaderUnit:
    path: str
    includes: List[str] = field(default_factory=list)
    macros: List[str] = field(default_factory=list)


@dataclass
class TranslationUnit:
    path: str
    includes: List[str] = field(default_factory=list)
    macros: List[str] = field(default_factory=list)
    globals: List[str] = field(default_factory=list)
    functions: List[str] = field(default_factory=list)


@dataclass
class ProjectIR:
    source_files: List[str] = field(default_factory=list)
    include_dirs: List[str] = field(default_factory=list)
    structs: Dict[str, StructDef] = field(default_factory=dict)
    globals: Dict[str, GlobalVar] = field(default_factory=dict)
    functions: Dict[str, FunctionDef] = field(default_factory=dict)
    headers: Dict[str, HeaderUnit] = field(default_factory=dict)
    units: Dict[str, TranslationUnit] = field(default_factory=dict)
    call_graph: Dict[str, Set[str]] = field(default_factory=dict)
