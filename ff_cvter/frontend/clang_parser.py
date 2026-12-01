from __future__ import annotations

from dataclasses import dataclass
import json
import os
import re
import subprocess
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple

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
    FieldDef,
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
    SizeofExpr,
    SourceLoc,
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


class UnsupportedConstructError(RuntimeError):
    """Raised when input C source uses an unsupported construct."""

    def __init__(self, file: str, line: int, kind: str, message: str) -> None:
        self.file = file
        self.line = line
        self.kind = kind
        self.message = message
        super().__init__(f"{file}:{line}: unsupported construct {kind}: {message}")


class ClangFrontendError(RuntimeError):
    """Raised when Clang fails to parse C sources."""


_ARR_RE = re.compile(r"^(.*)\[([^\[\]]+)\]\s*$")
_FUNC_RET_RE = re.compile(r"^(.*?)\s*\(([^()]*)\)\s*$")
_INCLUDE_RE = re.compile(r'^[ \t]*#[ \t]*include[ \t]+([<"][^>"]+[>"])', re.MULTILINE)
_DEFINE_RE = re.compile(r"^[ \t]*#[ \t]*define[ \t]+([A-Za-z_][A-Za-z0-9_]*)[ \t]+([^\r\n]+?)[ \t]*$", re.MULTILINE)


def parse_ctype(qual_type: str, scalar_typedefs: Optional[Dict[str, str]] = None) -> CType:
    s = qual_type.strip()
    # Strip restrict / __restrict
    s = re.sub(r"\b(__restrict__|__restrict|restrict)\b", "", s).strip()
    is_const = False
    if s.startswith("const "):
        is_const = True
        s = s[6:].strip()
    elif " const " in s or s.endswith(" const"):
        # Handle "float const *" or "const float *"
        if not s.endswith("*"):
            is_const = True
        s = re.sub(r"\bconst\b", "", s).strip()

    array_size: Optional[Any] = None
    m_arr = _ARR_RE.match(s)
    if m_arr:
        s = m_arr.group(1).strip()
        arr_expr = m_arr.group(2).strip()
        array_size = int(arr_expr) if arr_expr.isdigit() else arr_expr
        if s.startswith("const "):
            is_const = True
            s = s[6:].strip()

    ptr_depth = 0
    while s.endswith("*"):
        ptr_depth += 1
        s = s[:-1].strip()
        if s.endswith("const"):
            is_const = True
            s = s[:-5].strip()
        if s.startswith("const "):
            is_const = True
            s = s[6:].strip()

    if s.startswith("struct "):
        return CType(
            base="struct",
            struct_name=s[7:].strip(),
            ptr_depth=ptr_depth,
            is_const=is_const,
            array_size=array_size,
        )

    known_primitives = {
        "void",
        "int",
        "unsigned int",
        "long",
        "unsigned long",
        "long long",
        "unsigned long long",
        "short",
        "unsigned short",
        "char",
        "signed char",
        "unsigned char",
        "_Bool",
        "bool",
        "int8_t",
        "uint8_t",
        "int16_t",
        "uint16_t",
        "int32_t",
        "uint32_t",
        "int64_t",
        "uint64_t",
        "size_t",
        "float",
        "double",
        "long double",
    }
    if s in known_primitives:
        base = "bool" if s == "_Bool" else ("double" if s == "long double" else s)
        return CType(
            base=base,
            ptr_depth=ptr_depth,
            is_const=is_const,
            array_size=array_size,
        )

    if scalar_typedefs and s in scalar_typedefs:
        return CType(
            base=scalar_typedefs[s],
            ptr_depth=ptr_depth,
            is_const=is_const,
            array_size=array_size,
        )

    # Otherwise assume typedef'd struct name
    return CType(
        base="struct",
        struct_name=s,
        ptr_depth=ptr_depth,
        is_const=is_const,
        array_size=array_size,
    )


def _extract_return_type(
    func_qual_type: str,
    scalar_typedefs: Optional[Dict[str, str]] = None,
    desugared_qual_type: Optional[str] = None,
) -> CType:
    # Function qualType looks like "void (State *, float *, int)"
    idx = func_qual_type.find("(")
    ret_str = func_qual_type if idx == -1 else func_qual_type[:idx].strip()
    ct = parse_ctype(ret_str, scalar_typedefs)
    if ct.base == "struct" and desugared_qual_type:
        didx = desugared_qual_type.find("(")
        dret = desugared_qual_type if didx == -1 else desugared_qual_type[:didx].strip()
        desug = parse_ctype(dret, scalar_typedefs)
        if desug.base != "struct":
            return desug
    return ct


def _is_system_path(path: str) -> bool:
    norm = os.path.realpath(path)
    prefixes = (
        "/usr/",
        "/Library/Developer/",
        "/System/",
        "/Applications/Xcode",
        "<",
    )
    return any(norm.startswith(p) for p in prefixes)


class _LocTracker:
    """Tracks Clang's delta-encoded file/line across AST nodes."""

    def __init__(self) -> None:
        self.current_file: str = ""
        self.current_line: int = 0

    def resolve(self, node: Dict[str, Any]) -> SourceLoc:
        loc = node.get("loc") or {}
        if not loc and node.get("range"):
            loc = node["range"].get("begin") or {}
        # Prefer expansionLoc when macro-expanded so we attribute to user source line/file
        eff = loc.get("expansionLoc") or loc
        if "file" in eff and eff["file"]:
            self.current_file = os.path.realpath(eff["file"])
        elif "file" in loc and loc["file"]:
            self.current_file = os.path.realpath(loc["file"])
        if "line" in eff:
            self.current_line = int(eff["line"])
        elif "line" in loc:
            self.current_line = int(loc["line"])
        col = int(eff.get("col", loc.get("col", 0)))
        return SourceLoc(file=self.current_file, line=self.current_line, col=col)


class _AstLowerer:
    def __init__(self, project: ProjectIR, project_roots: Set[str], source_set: Set[str]) -> None:
        self.project = project
        self.project_roots = project_roots
        self.source_set = source_set
        self.tracker = _LocTracker()
        self.anon_records_by_clang_id: Dict[str, StructDef] = {}
        self.last_anon_struct: Optional[StructDef] = None
        self.local_counter = 0
        self.expr_counter = 0
        self.current_func: str = ""
        self.current_scope_vars: List[Dict[str, str]] = []
        self.used_var_ids: Set[str] = set()
        self.global_ids: Dict[str, str] = {}
        self.scalar_typedefs: Dict[str, str] = {}
        self.deferred_header_errors: Dict[str, UnsupportedConstructError] = {}
        self.emitted_nonstatic_fns: Set[str] = set()
        self.emitted_globals: Set[str] = set()

    def _resolve_type_dict(self, type_dict: Optional[Dict[str, Any]], fallback: str = "int") -> CType:
        td = type_dict or {}
        ct = parse_ctype(td.get("qualType", fallback), self.scalar_typedefs)
        if ct.base == "struct" and "desugaredQualType" in td:
            desug = parse_ctype(td["desugaredQualType"], self.scalar_typedefs)
            if desug.base != "struct":
                return desug
        return ct

    def is_project_file(self, path: str) -> bool:
        if not path or path.startswith("<"):
            return False
        real = os.path.realpath(path)
        if _is_system_path(real):
            return False
        if real in self.source_set:
            return True
        for root in self.project_roots:
            if real == root or real.startswith(root + os.sep):
                return True
        return False

    def next_expr_id(self) -> str:
        self.expr_counter += 1
        prefix = self.current_func or "global"
        return f"{prefix}::e{self.expr_counter}"

    def lookup_var(self, name: str) -> str:
        for scope in reversed(self.current_scope_vars):
            if name in scope:
                return scope[name]
        return self.global_ids.get(name, f"global::{name}")

    def lower_tu(self, tu_path: str, ast_json: Dict[str, Any]) -> None:
        real_tu = os.path.realpath(tu_path)
        tu = self.project.units.setdefault(real_tu, TranslationUnit(path=real_tu))
        self._scan_preprocessor_metadata(real_tu, tu)

        self.tracker = _LocTracker()
        inner = ast_json.get("inner") or []
        for decl in inner:
            loc = self.tracker.resolve(decl)
            if decl.get("isImplicit"):
                continue
            if not self.is_project_file(loc.file):
                continue

            kind = decl.get("kind")
            if kind == "RecordDecl":
                self._lower_record_decl(decl, loc)
            elif kind == "TypedefDecl":
                self._lower_typedef_decl(decl, loc)
            elif kind == "VarDecl":
                is_extern = decl.get("storageClass", "") == "extern"
                g = self._lower_global_var(decl, loc)
                if g and not is_extern:
                    if loc.file == real_tu and g.name not in tu.globals:
                        tu.globals.append(g.name)
                    elif loc.file != real_tu and g.init is not None and g.name not in self.emitted_globals:
                        tu.globals.append(g.name)
                        self.emitted_globals.add(g.name)
            elif kind == "FunctionDecl":
                in_header = loc.file != real_tu
                if in_header and decl.get("storageClass", "") == "static":
                    try:
                        fn = self._lower_function_decl(decl, loc, real_tu)
                    except UnsupportedConstructError as exc:
                        fname = decl.get("name", "")
                        if fname:
                            self.deferred_header_errors[fname] = exc
                        self.current_scope_vars = []
                        self.used_var_ids = set()
                        self.current_func = ""
                        continue
                else:
                    fn = self._lower_function_decl(decl, loc, real_tu)
                has_body = any(ch.get("kind") == "CompoundStmt" for ch in (decl.get("inner") or []))
                if fn and fn.is_definition and has_body:
                    if not in_header:
                        if fn.name not in tu.functions:
                            tu.functions.append(fn.name)
                    elif fn.is_static:
                        if fn.name not in tu.functions:
                            tu.functions.append(fn.name)
                    elif fn.name not in self.emitted_nonstatic_fns:
                        tu.functions.append(fn.name)
                        self.emitted_nonstatic_fns.add(fn.name)

    def _scan_preprocessor_metadata(self, path: str, tu: TranslationUnit) -> None:
        if os.path.exists(path):
            with open(path, "r", encoding="utf-8") as f:
                text = f.read()
            std_header_names = {
                "string.h",
                "stdlib.h",
                "stdio.h",
                "stdint.h",
                "stdbool.h",
                "stddef.h",
                "limits.h",
                "inttypes.h",
            }
            raw_includes = _INCLUDE_RE.findall(text)
            resolved_tu_includes: List[str] = []
            # Also recursively scan local headers included via "..."
            queue: List[Tuple[str, List[str], Optional[List[str]]]] = [
                (os.path.dirname(path), raw_includes, resolved_tu_includes)
            ]
            while queue:
                base_dir, incs, out_list = queue.pop(0)
                for inc in incs:
                    if inc.startswith('"') and inc.endswith('"'):
                        rel = inc[1:-1]
                        found = False
                        for cand_dir in [base_dir] + list(self.project.include_dirs):
                            cand = os.path.realpath(os.path.join(cand_dir, rel))
                            if os.path.exists(cand):
                                found = True
                                if out_list is not None and inc not in out_list:
                                    out_list.append(inc)
                                if cand not in self.project.headers:
                                    with open(cand, "r", encoding="utf-8") as hf:
                                        htext = hf.read()
                                    h_incs = _INCLUDE_RE.findall(htext)
                                    h_macros = []
                                    for hm in _DEFINE_RE.finditer(htext):
                                        hname, hval = hm.group(1), hm.group(2)
                                        if not hname.endswith("_H") and hval:
                                            h_macros.append(f"#define {hname} {hval}")
                                    resolved_h_incs: List[str] = []
                                    self.project.headers[cand] = HeaderUnit(
                                        path=cand, includes=resolved_h_incs, macros=h_macros
                                    )
                                    queue.append((os.path.dirname(cand), h_incs, resolved_h_incs))
                                break
                        if not found and rel in std_header_names and out_list is not None:
                            ang = f"<{rel}>"
                            if ang not in out_list:
                                out_list.append(ang)
                        # Otherwise skip non-existent local headers skipped by preprocessor conditionals (e.g. #ifdef HAVE_CONFIG_H)
                    elif out_list is not None and inc not in out_list:
                        out_list.append(inc)
            tu.includes = resolved_tu_includes
            for m in _DEFINE_RE.finditer(text):
                name, val = m.group(1), m.group(2)
                if not name.endswith("_H") and val:
                    tu.macros.append(f"#define {name} {val}")

    def _lower_record_decl(self, decl: Dict[str, Any], loc: SourceLoc) -> None:
        tag = decl.get("tagUsed", "struct")
        if tag == "union":
            raise UnsupportedConstructError(loc.file, loc.line, "union", "Unions are not supported")
        if not decl.get("completeDefinition"):
            return
        raw_name = decl.get("name") or ""
        clang_id = decl.get("id", "")
        struct_key = raw_name or f"__anon_struct_{clang_id}"

        fields: List[FieldDef] = []
        for child in decl.get("inner") or []:
            floc = self.tracker.resolve(child)
            if child.get("kind") == "FieldDecl":
                fname = child.get("name", "")
                ctype = self._resolve_type_dict(child.get("type"))
                fields.append(
                    FieldDef(
                        name=fname,
                        field_id=f"{struct_key}::{fname}",
                        ctype=ctype,
                        loc=floc,
                    )
                )
        sdef = StructDef(
            name=struct_key,
            fields=fields,
            typedef_name=raw_name or None,
            defined_in=loc.file,
            loc=loc,
        )
        self.anon_records_by_clang_id[clang_id] = sdef
        self.last_anon_struct = sdef if not raw_name else None
        if raw_name:
            self.project.structs[raw_name] = sdef

    def _lower_typedef_decl(self, decl: Dict[str, Any], loc: SourceLoc) -> None:
        tname = decl.get("name", "")
        if not tname:
            return
        inner = decl.get("inner") or []
        if inner and inner[0].get("kind") == "PointerType":
            ctype = self._resolve_type_dict(decl.get("type"), "void *")
            hu = self.project.headers.get(os.path.realpath(loc.file))
            if hu is not None and (tname, ctype) not in hu.pointer_typedefs:
                hu.pointer_typedefs.append((tname, ctype))
            return
        # Find referenced RecordDecl id in inner ElaboratedType/RecordType
        target_id: Optional[str] = None
        for child in inner:
            if "ownedTagDecl" in child:
                target_id = child["ownedTagDecl"].get("id")
                break
            for sub in child.get("inner") or []:
                if sub.get("kind") == "RecordType" and "decl" in sub:
                    target_id = sub["decl"].get("id")
                    break

        sdef: Optional[StructDef] = None
        if target_id and target_id in self.anon_records_by_clang_id:
            sdef = self.anon_records_by_clang_id[target_id]
        elif self.last_anon_struct is not None:
            sdef = self.last_anon_struct

        if sdef is not None:
            old_key = sdef.name
            sdef.name = tname
            sdef.typedef_name = tname
            for f in sdef.fields:
                f.field_id = f"{tname}::{f.name}"
            if old_key in self.project.structs and old_key != tname:
                del self.project.structs[old_key]
            self.project.structs[tname] = sdef
            self.last_anon_struct = None
            return

        # Track non-struct scalar typedefs (e.g. artsample_t, opus_val16)
        td = decl.get("type") or {}
        base_ct = self._resolve_type_dict(td)
        if base_ct.base != "struct" and base_ct.ptr_depth == 0 and base_ct.array_size is None:
            self.scalar_typedefs[tname] = base_ct.base

    def _lower_global_var(self, decl: Dict[str, Any], loc: SourceLoc) -> Optional[GlobalVar]:
        name = decl.get("name", "")
        if not name:
            return None
        ctype = self._resolve_type_dict(decl.get("type"))
        storage = decl.get("storageClass", "")
        is_static = storage == "static"
        var_id = f"global::{name}"
        self.global_ids[name] = var_id
        init_expr: Optional[Expr] = None
        for child in decl.get("inner") or []:
            if child.get("kind") not in ("UnusedAttr", "ConstAttr"):
                init_expr = self._lower_expr(child)
                break
        if var_id in self.project.globals and self.project.globals[var_id].init is not None:
            return self.project.globals[var_id]
        g = GlobalVar(
            name=name,
            var_id=var_id,
            ctype=ctype,
            init=init_expr,
            is_static=is_static,
            defined_in=loc.file,
            loc=loc,
        )
        self.project.globals[name] = g
        return g

    def _lower_function_decl(
        self, decl: Dict[str, Any], loc: SourceLoc, real_tu: str
    ) -> Optional[FunctionDef]:
        name = decl.get("name", "")
        if not name:
            return None
        tdict = decl.get("type") or {}
        func_qtype = tdict.get("qualType", "void ()")
        ret_type = _extract_return_type(
            func_qtype,
            self.scalar_typedefs,
            tdict.get("desugaredQualType"),
        )
        is_static = decl.get("storageClass", "") == "static"

        params: List[ParamDef] = []
        body_node: Optional[Dict[str, Any]] = None
        for child in decl.get("inner") or []:
            ckind = child.get("kind")
            cloc = self.tracker.resolve(child)
            if ckind == "ParmVarDecl":
                pname = child.get("name") or f"arg{len(params)}"
                params.append(
                    ParamDef(
                        name=pname,
                        param_id=f"{name}::{pname}",
                        ctype=self._resolve_type_dict(child.get("type")),
                        loc=cloc,
                    )
                )
            elif ckind == "CompoundStmt":
                body_node = child

        existing = self.project.functions.get(name)
        declared_in = list(existing.declared_in) if existing else []
        if loc.file not in declared_in and loc.file != real_tu:
            declared_in.append(loc.file)

        if body_node is None:
            if existing is not None:
                existing.declared_in = declared_in
                return existing
            fn = FunctionDef(
                name=name,
                return_type=ret_type,
                params=params,
                body=None,
                is_static=is_static,
                declared_in=declared_in,
                defined_in="",
                loc=loc,
            )
            self.project.functions[name] = fn
            return fn

        # Lower body
        self.current_func = name
        self.expr_counter = 0
        self.used_var_ids = {p.param_id for p in params}
        self.current_scope_vars = [{p.name: p.param_id for p in params}]
        self.project.call_graph.setdefault(name, set())
        body_stmt = self._lower_compound_stmt(body_node)
        self.current_scope_vars = []
        self.used_var_ids = set()
        self.current_func = ""

        fn = FunctionDef(
            name=name,
            return_type=ret_type,
            params=params,
            body=body_stmt,
            is_static=is_static,
            declared_in=declared_in,
            defined_in=loc.file,
            loc=loc,
        )
        self.project.functions[name] = fn
        return fn

    def _lower_compound_stmt(self, node: Dict[str, Any]) -> BlockStmt:
        loc = self.tracker.resolve(node)
        self.current_scope_vars.append({})
        stmts: List[Stmt] = []
        for child in node.get("inner") or []:
            lowered = self._lower_stmt_list(child)
            stmts.extend(lowered)
        self.current_scope_vars.pop()
        return BlockStmt(loc=loc, stmts=stmts)

    def _lower_stmt_list(self, node: Dict[str, Any]) -> List[Stmt]:
        if not node:
            return []
        loc = self.tracker.resolve(node)
        kind = node.get("kind")

        if kind == "CompoundStmt":
            return [self._lower_compound_stmt(node)]
        if kind == "NullStmt":
            return []
        if kind == "DeclStmt":
            out: List[Stmt] = []
            for v in node.get("inner") or []:
                vloc = self.tracker.resolve(v)
                if v.get("kind") == "VarDecl":
                    vname = v.get("name", "")
                    vctype = self._resolve_type_dict(v.get("type"))
                    vid = f"{self.current_func}::var_{vname}"
                    if vid in self.used_var_ids:
                        self.local_counter += 1
                        vid = f"{self.current_func}::var_{vname}_{self.local_counter}"
                    self.used_var_ids.add(vid)
                    self.current_scope_vars[-1][vname] = vid
                    init_expr: Optional[Expr] = None
                    for sub in v.get("inner") or []:
                        if sub.get("kind") not in ("UnusedAttr",):
                            init_expr = self._lower_expr(sub)
                            break
                    out.append(
                        VarDeclStmt(loc=vloc, name=vname, var_id=vid, ctype=vctype, init=init_expr)
                    )
            return out
        if kind == "IfStmt":
            inner = node.get("inner") or []
            has_else = bool(node.get("hasElse"))
            cond_expr = self._lower_expr(inner[0])
            then_stmt = self._lower_stmt_single(inner[1])
            else_stmt = self._lower_stmt_single(inner[2]) if has_else and len(inner) > 2 else None
            return [IfStmt(loc=loc, cond=cond_expr, then_branch=then_stmt, else_branch=else_stmt)]
        if kind == "ForStmt":
            inner = node.get("inner") or []
            # Clang ForStmt layout: [init, cond_var, cond, inc, body]
            self.current_scope_vars.append({})
            init_stmt: Optional[Stmt] = None
            if len(inner) > 0 and inner[0]:
                inits = self._lower_stmt_list(inner[0])
                if len(inits) == 1:
                    init_stmt = inits[0]
                elif len(inits) > 1:
                    init_stmt = BlockStmt(loc=loc, stmts=inits)
            cond_expr = self._lower_expr(inner[2]) if len(inner) > 2 and inner[2] else None
            inc_expr = self._lower_expr(inner[3]) if len(inner) > 3 and inner[3] else None
            body_stmt = (
                self._lower_stmt_single(inner[4])
                if len(inner) > 4 and inner[4]
                else BlockStmt(loc=loc)
            )
            self.current_scope_vars.pop()
            return [ForStmt(loc=loc, init=init_stmt, cond=cond_expr, inc=inc_expr, body=body_stmt)]
        if kind == "WhileStmt":
            inner = node.get("inner") or []
            cond_expr = self._lower_expr(inner[0])
            body_stmt = self._lower_stmt_single(inner[1])
            return [WhileStmt(loc=loc, cond=cond_expr, body=body_stmt)]
        if kind == "DoStmt":
            inner = node.get("inner") or []
            body_stmt = self._lower_stmt_single(inner[0])
            cond_expr = self._lower_expr(inner[1])
            return [DoWhileStmt(loc=loc, cond=cond_expr, body=body_stmt)]
        if kind == "SwitchStmt":
            inner = node.get("inner") or []
            cond_expr = self._lower_expr(inner[0])
            body_stmt = self._lower_stmt_single(inner[1])
            return [SwitchStmt(loc=loc, cond=cond_expr, body=body_stmt)]
        if kind == "CaseStmt":
            inner = node.get("inner") or []
            val_expr = self._lower_expr(inner[0])
            body_stmt = self._lower_stmt_single(inner[1])
            return [CaseStmt(loc=loc, value=val_expr, body=body_stmt)]
        if kind == "DefaultStmt":
            inner = node.get("inner") or []
            body_stmt = self._lower_stmt_single(inner[0])
            return [DefaultStmt(loc=loc, body=body_stmt)]
        if kind == "ReturnStmt":
            inner = node.get("inner") or []
            val = self._lower_expr(inner[0]) if inner else None
            return [ReturnStmt(loc=loc, value=val)]
        if kind == "BreakStmt":
            return [BreakStmt(loc=loc)]
        if kind == "ContinueStmt":
            return [ContinueStmt(loc=loc)]
        if kind in ("GotoStmt", "IndirectGotoStmt"):
            raise UnsupportedConstructError(loc.file, loc.line, kind, "goto is not supported")

        # Expression statement
        expr = self._lower_expr(node)
        return [ExprStmt(loc=loc, expr=expr)]

    def _lower_stmt_single(self, node: Dict[str, Any]) -> Stmt:
        lst = self._lower_stmt_list(node)
        if not lst:
            return BlockStmt(loc=self.tracker.resolve(node))
        if len(lst) == 1:
            return lst[0]
        return BlockStmt(loc=lst[0].loc, stmts=lst)

    def _lower_expr(self, node: Dict[str, Any]) -> Expr:
        loc = self.tracker.resolve(node)
        kind = node.get("kind", "")
        ctype = self._resolve_type_dict(node.get("type"))
        inner = node.get("inner") or []

        if kind == "ParenExpr":
            return self._lower_expr(inner[0])

        if kind == "ImplicitCastExpr":
            cast_kind = node.get("castKind", "")
            sub = self._lower_expr(inner[0])
            if cast_kind in (
                "LValueToRValue",
                "ArrayToPointerDecay",
                "FunctionToPointerDecay",
                "BuiltinFnToFnPtr",
                "NoOp",
            ):
                return sub
            return CastExpr(
                node_id=self.next_expr_id(),
                ctype=ctype,
                loc=loc,
                operand=sub,
                is_implicit=True,
            )

        if kind == "CStyleCastExpr":
            sub = self._lower_expr(inner[0])
            return CastExpr(
                node_id=self.next_expr_id(),
                ctype=ctype,
                loc=loc,
                operand=sub,
                is_implicit=False,
            )

        if kind == "FloatingLiteral":
            val = float(node.get("value", "0.0"))
            return FloatLit(node_id=self.next_expr_id(), ctype=ctype, loc=loc, value=val)

        if kind == "IntegerLiteral":
            val = int(node.get("value", 0))
            return IntLit(node_id=self.next_expr_id(), ctype=ctype, loc=loc, value=val)

        if kind == "DeclRefExpr":
            ref = node.get("referencedDecl") or {}
            name = ref.get("name", "")
            rkind = ref.get("kind", "")
            if rkind == "EnumConstantDecl":
                # Preserve enum constant name
                return VarRef(
                    node_id=self.next_expr_id(),
                    ctype=ctype,
                    loc=loc,
                    name=name,
                    target_id=f"enum::{name}",
                )
            target_id = self.lookup_var(name)
            return VarRef(
                node_id=self.next_expr_id(),
                ctype=ctype,
                loc=loc,
                name=name,
                target_id=target_id,
            )

        if kind == "MemberExpr":
            base = self._lower_expr(inner[0])
            mname = node.get("name", "")
            is_arrow = bool(node.get("isArrow"))
            base_struct = base.ctype.struct_name or ""
            target_id = f"{base_struct}::{mname}" if base_struct else mname
            return MemberAccess(
                node_id=self.next_expr_id(),
                ctype=ctype,
                loc=loc,
                base=base,
                member=mname,
                is_arrow=is_arrow,
                struct_name=base_struct,
                target_id=target_id,
            )

        if kind == "ArraySubscriptExpr":
            base = self._lower_expr(inner[0])
            idx = self._lower_expr(inner[1])
            return ArraySubscript(
                node_id=self.next_expr_id(),
                ctype=ctype,
                loc=loc,
                base=base,
                index=idx,
            )

        if kind == "UnaryOperator":
            op = node.get("opcode", "")
            is_postfix = bool(node.get("isPostfix"))
            operand = self._lower_expr(inner[0])
            return UnaryOp(
                node_id=self.next_expr_id(),
                ctype=ctype,
                loc=loc,
                op=op,
                operand=operand,
                is_postfix=is_postfix,
            )

        if kind in ("BinaryOperator", "CompoundAssignOperator"):
            op = node.get("opcode", "")
            lhs = self._lower_expr(inner[0])
            rhs = self._lower_expr(inner[1])
            return BinaryOp(
                node_id=self.next_expr_id(),
                ctype=ctype,
                loc=loc,
                op=op,
                lhs=lhs,
                rhs=rhs,
            )

        if kind == "ConditionalOperator":
            return TernaryOp(
                node_id=self.next_expr_id(),
                ctype=ctype,
                loc=loc,
                cond=self._lower_expr(inner[0]),
                then_expr=self._lower_expr(inner[1]),
                else_expr=self._lower_expr(inner[2]),
            )

        if kind == "CallExpr":
            callee_expr = self._lower_expr(inner[0])
            if not isinstance(callee_expr, VarRef):
                raise UnsupportedConstructError(
                    loc.file, loc.line, "IndirectCall", "Function pointers / indirect calls are not supported"
                )
            callee_name = callee_expr.name
            if callee_name in ("malloc", "calloc", "realloc", "free"):
                raise UnsupportedConstructError(
                    loc.file, loc.line, "DynamicAlloc", f"Dynamic memory call '{callee_name}' is not supported"
                )
            if self.current_func:
                self.project.call_graph.setdefault(self.current_func, set()).add(callee_name)
            if callee_name in ("__builtin___memset_chk", "__builtin_memset") and len(inner) >= 4:
                callee_name = "memset"
                args = [self._lower_expr(a) for a in inner[1:4]]
            elif callee_name in ("__builtin___memcpy_chk", "__builtin_memcpy") and len(inner) >= 4:
                callee_name = "memcpy"
                args = [self._lower_expr(a) for a in inner[1:4]]
            else:
                args = [self._lower_expr(a) for a in inner[1:]]
            return CallExpr(
                node_id=self.next_expr_id(),
                ctype=ctype,
                loc=loc,
                callee=callee_name,
                args=args,
            )

        if kind == "InitListExpr":
            elems = [self._lower_expr(e) for e in inner]
            return InitListExpr(node_id=self.next_expr_id(), ctype=ctype, loc=loc, elements=elems)

        if kind == "CompoundLiteralExpr" and inner:
            init_node = inner[0]
            elems = [self._lower_expr(e) for e in (init_node.get("inner") or [])]
            return CompoundLiteralExpr(node_id=self.next_expr_id(), ctype=ctype, loc=loc, elements=elems)

        if kind == "UnaryExprOrTypeTraitExpr":
            arg_type_info = node.get("argType")
            if arg_type_info:
                arg_ct = self._resolve_type_dict(arg_type_info)
                return SizeofExpr(node_id=self.next_expr_id(), ctype=ctype, loc=loc, arg_type=arg_ct)
            arg_ex = self._lower_expr(inner[0]) if inner else None
            return SizeofExpr(node_id=self.next_expr_id(), ctype=ctype, loc=loc, arg_expr=arg_ex)

        if kind == "ConstantExpr" and inner:
            return self._lower_expr(inner[0])

        raise UnsupportedConstructError(
            loc.file, loc.line, kind, f"AST expression kind '{kind}' is not supported"
        )


def parse_project(
    source_files: Iterable[str],
    include_dirs: Iterable[str] = (),
    defines: Iterable[str] = (),
) -> ProjectIR:
    """Parse one or more C files via Clang JSON AST into a unified ProjectIR."""
    src_list = [os.path.realpath(p) for p in source_files]
    inc_list = [os.path.realpath(d) for d in include_dirs]
    if not src_list:
        raise ValueError("No source files provided")

    project = ProjectIR(source_files=src_list, include_dirs=inc_list)
    project_roots: Set[str] = {os.path.dirname(p) for p in src_list} | set(inc_list)
    source_set = set(src_list)
    lowerer = _AstLowerer(project=project, project_roots=project_roots, source_set=source_set)

    inc_flags: List[str] = []
    for d in inc_list:
        inc_flags.extend(["-I", d])
    # Always include each source file's parent directory
    seen_dirs = set(inc_list)
    for s in src_list:
        d = os.path.dirname(s)
        if d not in seen_dirs:
            inc_flags.extend(["-I", d])
            seen_dirs.add(d)
    def_flags = [f"-D{d}" for d in defines]

    for src in src_list:
        cmd = [
            "clang",
            "-fsyntax-only",
            "-Xclang",
            "-ast-dump=json",
            "-std=c11",
            *inc_flags,
            *def_flags,
            src,
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True)
        if proc.returncode != 0:
            raise ClangFrontendError(f"Clang failed on {src}:\n{proc.stderr}")
        try:
            ast_json = json.loads(proc.stdout)
        except json.JSONDecodeError as exc:
            raise ClangFrontendError(f"Invalid Clang JSON AST for {src}: {exc}") from exc
        lowerer.lower_tu(src, ast_json)

    called_fns: Set[str] = {
        callee for callees in project.call_graph.values() for callee in callees
    }
    for fn_name, exc in lowerer.deferred_header_errors.items():
        if fn_name in called_fns:
            raise exc

    return project
