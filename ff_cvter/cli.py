from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Any, Dict, List, Optional

from ff_cvter.codegen.backends import DEFAULT_BACKEND_REGISTRY
from ff_cvter.codegen.c_emitter import emit_fixed_project
from ff_cvter.frontend.clang_parser import parse_project
from ff_cvter.passes.vectorize import vectorize_project
from ff_cvter.profiler.instrument import ProfileData
from ff_cvter.profiler.runner import run_profile
from ff_cvter.quantizer.allocator import allocate_qformats, refine_quant_plan
from ff_cvter.quantizer.policies import DEFAULT_POLICY_REGISTRY
from ff_cvter.verifier.differential import verify_differential


def _load_config(config_path: Optional[str]) -> Dict[str, Any]:
    if not config_path:
        return {}
    with open(config_path, "r", encoding="utf-8") as f:
        return json.load(f)


def _add_common_project_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("sources", nargs="+", help="Input C source files (.c)")
    parser.add_argument("-I", "--include-dir", action="append", default=[], help="Additional include directories")
    parser.add_argument("-D", "--define", action="append", default=[], help="Preprocessor macro definitions")
    parser.add_argument("--json", action="store_true", help="Emit machine-readable JSON output")


def _cmd_analyze(args: argparse.Namespace) -> int:
    project = parse_project(args.sources, include_dirs=args.include_dir, defines=args.define)
    payload = {
        "sources": project.source_files,
        "headers": sorted(project.headers.keys()),
        "structs": {
            name: [
                {"name": f.name, "field_id": f.field_id, "type": f.ctype.c_spelling()}
                for f in s.fields
            ]
            for name, s in sorted(project.structs.items())
        },
        "globals": [
            {"name": g.name, "var_id": g.var_id, "type": g.ctype.c_spelling()}
            for g in project.globals.values()
        ],
        "functions": {
            name: {
                "return": fn.return_type.c_spelling(),
                "params": [{"name": p.name, "param_id": p.param_id, "type": p.ctype.c_spelling()} for p in fn.params],
                "defined_in": fn.defined_in,
                "calls": sorted(project.call_graph.get(name, set())),
            }
            for name, fn in sorted(project.functions.items())
            if fn.is_definition
        },
    }
    if args.json:
        print(json.dumps(payload, indent=2))
    else:
        print(f"Analyzed {len(project.source_files)} file(s), {len(payload['structs'])} struct(s), {len(payload['functions'])} function(s).")
        for fn, info in payload["functions"].items():
            calls = ", ".join(info["calls"]) or "-"
            print(f"  {fn}: calls [{calls}]")
    return 0


def _cmd_profile(args: argparse.Namespace) -> int:
    project = parse_project(args.sources, include_dirs=args.include_dir, defines=args.define)
    profile = run_profile(project, driver_c=args.driver, include_dirs=args.include_dir, defines=args.define)
    out_dict = profile.to_dict()
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(out_dict, f, indent=2)
    if args.json:
        print(json.dumps(out_dict, indent=2))
    else:
        print(f"Profiled {len(out_dict)} float/double symbol(s):")
        for vid, st in out_dict.items():
            print(f"  {vid}: min={st['min']:.6g}, max={st['max']:.6g}, max_abs={st['max_abs']:.6g}")
    return 0


def _cmd_convert(args: argparse.Namespace) -> int:
    project = parse_project(args.sources, include_dirs=args.include_dir, defines=args.define)
    cfg = _load_config(args.config)
    overrides: Dict[str, str] = cfg.get("overrides", {})
    if args.profile:
        profile = ProfileData.from_json_file(args.profile)
    elif args.driver:
        profile = run_profile(project, driver_c=args.driver, include_dirs=args.include_dir, defines=args.define)
    else:
        profile = ProfileData()

    plan = allocate_qformats(
        project,
        profile,
        policy_name=args.policy,
        overrides=overrides,
        headroom_bits=args.headroom,
    )
    vec_proj, vec_report = vectorize_project(project, plan)
    emit_res = emit_fixed_project(
        vec_proj,
        plan,
        out_dir=args.out,
        backend=args.backend,
        vec_report=vec_report,
        emit_bridge=not args.no_bridge,
    )
    payload = {
        "out_dir": emit_res.out_dir,
        "policy": args.policy,
        "backend": args.backend,
        "c_files": [os.path.basename(p) for p in emit_res.c_files],
        "h_files": [os.path.basename(p) for p in emit_res.h_files],
        "vectorized_loops": vec_report.to_list(),
        "quant_plan": plan.to_dict(),
    }
    if args.json:
        print(json.dumps(payload, indent=2))
    else:
        print(f"Generated fixed-point C in {emit_res.out_dir} ({len(vec_report.vectorized_loops)} SIMD loops vectorized)")
    return 0


def _cmd_verify(args: argparse.Namespace) -> int:
    project = parse_project(args.sources, include_dirs=args.include_dir, defines=args.define)
    manifest_path = os.path.join(args.fixed_dir, "manifest.json")
    with open(manifest_path, "r", encoding="utf-8") as f:
        manifest = json.load(f)
    from ff_cvter.ir.types import QFormat
    from ff_cvter.quantizer.allocator import QuantPlan
    from ff_cvter.codegen.c_emitter import EmitResult

    qp_raw = manifest["quant_plan"]
    plan = QuantPlan(
        policy_name=qp_raw["policy"],
        formats={k: QFormat.parse(v) for k, v in qp_raw["symbols"].items()},
        return_formats={k: QFormat.parse(v) for k, v in qp_raw["returns"].items()},
        roles=qp_raw.get("roles", {}),
    )
    emit_res = EmitResult(
        out_dir=os.path.realpath(args.fixed_dir),
        c_files=[os.path.join(os.path.realpath(args.fixed_dir), c) for c in manifest["c_files"]],
        h_files=[os.path.join(os.path.realpath(args.fixed_dir), h) for h in manifest["h_files"]],
        bridge_c=os.path.join(os.path.realpath(args.fixed_dir), "ff_bridge.c"),
        bridge_redirect_h=os.path.join(os.path.realpath(args.fixed_dir), "ff_bridge_redirect.h"),
        manifest_path=manifest_path,
    )
    res = verify_differential(
        project,
        plan,
        emit_res,
        driver_c=args.driver,
        include_dirs=args.include_dir,
        defines=args.define,
        min_sqnr_db=args.min_sqnr,
        max_abs_err=args.max_abs_err,
        max_overflows=args.max_overflows,
    )
    if args.json:
        print(json.dumps(res.to_dict(), indent=2))
    else:
        status = "PASS" if res.passed else "FAIL"
        print(
            f"[{status}] samples={res.sample_count} SQNR={res.sqnr_db:.2f} dB "
            f"max_err={res.max_abs_error:.6g} overflows={res.overflow_count} "
            f"simd({res.simd_backend})_bit_exact={res.simd_bit_exact} "
            f"avx2_compile={res.avx2_compile_ok}"
        )
        for r in res.reasons:
            print(f"  - {r}")
    return 0 if res.passed else 1


def _cmd_run(args: argparse.Namespace) -> int:
    project = parse_project(args.sources, include_dirs=args.include_dir, defines=args.define)
    cfg = _load_config(args.config)
    overrides: Dict[str, str] = cfg.get("overrides", {})

    profile = run_profile(project, driver_c=args.driver, include_dirs=args.include_dir, defines=args.define)
    plan = allocate_qformats(
        project,
        profile,
        policy_name=args.policy,
        overrides=overrides,
        headroom_bits=args.headroom,
    )

    refinements: List[str] = []
    max_iters = 4 if args.auto_refine else 1
    emit_res = None
    vec_report = None
    verify_res = None

    for attempt in range(max_iters):
        vec_proj, vec_report = vectorize_project(project, plan)
        emit_res = emit_fixed_project(
            vec_proj,
            plan,
            out_dir=args.out,
            backend=args.backend,
            vec_report=vec_report,
            emit_bridge=True,
        )
        verify_res = verify_differential(
            project,
            plan,
            emit_res,
            driver_c=args.driver,
            include_dirs=args.include_dir,
            defines=args.define,
            min_sqnr_db=args.min_sqnr,
            max_abs_err=args.max_abs_err,
            max_overflows=args.max_overflows,
        )
        if verify_res.passed or not args.auto_refine or attempt + 1 >= max_iters:
            break
        plan, action = refine_quant_plan(plan, verify_res.overflow_count, verify_res.sqnr_db, args.min_sqnr)
        refinements.append(action)

    assert emit_res is not None and vec_report is not None and verify_res is not None
    payload = {
        "out_dir": emit_res.out_dir,
        "policy": args.policy,
        "backend": args.backend,
        "refinements": refinements,
        "vectorized_loops": vec_report.to_list(),
        "verification": verify_res.to_dict(),
        "quant_plan": plan.to_dict(),
    }
    if args.json:
        print(json.dumps(payload, indent=2))
    else:
        status = "PASS" if verify_res.passed else "FAIL"
        print(
            f"[{status}] out={emit_res.out_dir} simd_loops={len(vec_report.vectorized_loops)} "
            f"SQNR={verify_res.sqnr_db:.2f} dB max_err={verify_res.max_abs_error:.6g} "
            f"overflows={verify_res.overflow_count} simd({verify_res.simd_backend})_bit_exact={verify_res.simd_bit_exact} "
            f"avx2_compile={verify_res.avx2_compile_ok}"
        )
        if not verify_res.passed:
            for r in verify_res.reasons:
                print(f"  - {r}")
    return 0 if verify_res.passed else 1


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="ff-cvter",
        description="Float-to-Fixed C Transpiler with SIMD Acceleration (NEON/AVX2) & 3-Way Verification",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_an = sub.add_parser("analyze", help="Parse multi-file C project and inspect structs/call graph")
    _add_common_project_args(p_an)
    p_an.set_defaults(func=_cmd_analyze)

    p_pr = sub.add_parser("profile", help="Instrument float C code and collect dynamic value ranges")
    _add_common_project_args(p_pr)
    p_pr.add_argument("--driver", required=True, help="C test driver path")
    p_pr.add_argument("--out", help="Optional path to save profile.json")
    p_pr.set_defaults(func=_cmd_profile)

    p_cv = sub.add_parser("convert", help="Convert float C project to SIMD-accelerated fixed-point C")
    _add_common_project_args(p_cv)
    p_cv.add_argument("--driver", help="Driver C file (used for profiling if --profile not given)")
    p_cv.add_argument("--profile", help="Precomputed profile.json path")
    p_cv.add_argument("--policy", default="audio-mixed", choices=DEFAULT_POLICY_REGISTRY.names())
    p_cv.add_argument("--backend", default="auto", choices=DEFAULT_BACKEND_REGISTRY.names())
    p_cv.add_argument("--config", help="JSON config with Q-format overrides")
    p_cv.add_argument("--headroom", type=int, default=1, help="Extra integer headroom bits")
    p_cv.add_argument("--out", required=True, help="Output directory")
    p_cv.add_argument("--no-bridge", action="store_true", help="Skip generating ff_bridge verification files")
    p_cv.set_defaults(func=_cmd_convert)

    p_vf = sub.add_parser("verify", help="Run 3-way differential verification on generated fixed-point C")
    _add_common_project_args(p_vf)
    p_vf.add_argument("--fixed-dir", required=True, help="Generated fixed-point output directory")
    p_vf.add_argument("--driver", required=True, help="C test driver path")
    p_vf.add_argument("--min-sqnr", type=float, default=60.0)
    p_vf.add_argument("--max-abs-err", type=float, default=None)
    p_vf.add_argument("--max-overflows", type=int, default=0)
    p_vf.set_defaults(func=_cmd_verify)

    p_run = sub.add_parser("run", help="End-to-end analyze -> profile -> vectorize -> convert -> verify")
    _add_common_project_args(p_run)
    p_run.add_argument("--driver", required=True, help="C test driver path")
    p_run.add_argument("--policy", default="audio-mixed", choices=DEFAULT_POLICY_REGISTRY.names())
    p_run.add_argument("--backend", default="auto", choices=DEFAULT_BACKEND_REGISTRY.names())
    p_run.add_argument("--config", help="JSON config with Q-format overrides")
    p_run.add_argument("--headroom", type=int, default=1)
    p_run.add_argument("--min-sqnr", type=float, default=60.0)
    p_run.add_argument("--max-abs-err", type=float, default=None)
    p_run.add_argument("--max-overflows", type=int, default=0)
    p_run.add_argument("--auto-refine", action="store_true", help="Automatically adjust Q-formats if verification fails")
    p_run.add_argument("--out", required=True, help="Output directory")
    p_run.set_defaults(func=_cmd_run)

    return parser


def main(argv: Optional[List[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
