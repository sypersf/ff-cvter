from __future__ import annotations

from dataclasses import dataclass
import json
import math
import os
import platform
import subprocess
import tempfile
import time
from typing import Any, Dict, Iterable, List, Optional, Tuple

from ff_cvter.codegen.c_emitter import BridgeEmitter, EmitResult
from ff_cvter.ir.nodes import ProjectIR
from ff_cvter.quantizer.allocator import QuantPlan


@dataclass
class VerifyResult:
    passed: bool
    sample_count: int
    sqnr_db: float
    max_abs_error: float
    rms_error: float
    overflow_count: int
    simd_backend: str
    simd_bit_exact: bool
    simd_max_int_diff: int
    neon_compile_ok: bool
    avx2_compile_ok: bool
    float_time_ms: float
    scalar_time_ms: float
    simd_time_ms: float
    reasons: List[str]

    def to_dict(self) -> Dict[str, object]:
        return {
            "passed": self.passed,
            "sample_count": self.sample_count,
            "sqnr_db": round(self.sqnr_db, 4),
            "max_abs_error": self.max_abs_error,
            "rms_error": self.rms_error,
            "overflow_count": self.overflow_count,
            "simd_backend": self.simd_backend,
            "simd_bit_exact": self.simd_bit_exact,
            "simd_max_int_diff": self.simd_max_int_diff,
            "neon_compile_ok": self.neon_compile_ok,
            "avx2_compile_ok": self.avx2_compile_ok,
            "float_time_ms": round(self.float_time_ms, 3),
            "scalar_time_ms": round(self.scalar_time_ms, 3),
            "simd_time_ms": round(self.simd_time_ms, 3),
            "reasons": self.reasons,
        }


class VerificationBuildError(RuntimeError):
    """Raised when compiling or running verification binaries fails."""


def _run_timed_bin(exe: str, out_json_env: str, out_json_path: str) -> Tuple[Dict[str, Any], float]:
    env = os.environ.copy()
    env[out_json_env] = out_json_path
    t0 = time.perf_counter()
    proc = subprocess.run([exe], env=env, capture_output=True, text=True)
    dt_ms = (time.perf_counter() - t0) * 1000.0
    if proc.returncode != 0:
        raise VerificationBuildError(
            f"Verification binary {exe} exited {proc.returncode}:\n{proc.stderr}\n{proc.stdout}"
        )
    if not os.path.exists(out_json_path):
        raise VerificationBuildError(f"Verification binary {exe} did not write {out_json_path}")
    with open(out_json_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    return data, dt_ms


def _check_cross_compile(c_files: List[str], out_dir: str, target_flags: List[str]) -> bool:
    with tempfile.TemporaryDirectory(prefix="ff_cvter_xcheck_") as tmp:
        for cf in c_files:
            obj = os.path.join(tmp, os.path.basename(cf) + ".o")
            cmd = ["clang", "-O2", "-std=c11", "-I", out_dir, *target_flags, "-c", cf, "-o", obj]
            proc = subprocess.run(cmd, capture_output=True, text=True)
            if proc.returncode != 0:
                return False
    return True


def verify_differential(
    project: ProjectIR,
    plan: QuantPlan,
    emit_res: EmitResult,
    driver_c: str,
    include_dirs: Iterable[str] = (),
    defines: Iterable[str] = (),
    min_sqnr_db: float = 60.0,
    max_abs_err: Optional[float] = None,
    max_overflows: int = 0,
) -> VerifyResult:
    """Run 3-way differential verification: Float Reference vs Scalar Fixed vs SIMD Fixed."""
    driver_real = os.path.realpath(driver_c)
    if not os.path.exists(driver_real):
        raise FileNotFoundError(f"Driver not found: {driver_c}")
    if not emit_res.bridge_c or not emit_res.bridge_redirect_h:
        raise VerificationBuildError("Verification requires emit_bridge=True in emit_fixed_project")

    out_dir = os.path.realpath(emit_res.out_dir)
    orig_incs = ["-I", os.path.dirname(driver_real)]
    seen_inc = {os.path.dirname(driver_real)}
    for s in project.source_files:
        d = os.path.dirname(os.path.realpath(s))
        if d not in seen_inc:
            orig_incs.extend(["-I", d])
            seen_inc.add(d)
    for d in include_dirs:
        rd = os.path.realpath(d)
        if rd not in seen_inc:
            orig_incs.extend(["-I", rd])
            seen_inc.add(rd)
    def_flags = [f"-D{d}" for d in defines]

    with tempfile.TemporaryDirectory(prefix="ff_cvter_verify_") as vdir:
        # 1. Compile driver.o once against original float headers + redirect macros
        driver_o = os.path.join(vdir, "driver.o")
        comp_drv = subprocess.run(
            [
                "clang",
                "-O2",
                "-std=c11",
                *orig_incs,
                *def_flags,
                "-include",
                emit_res.bridge_redirect_h,
                "-c",
                driver_real,
                "-o",
                driver_o,
            ],
            capture_output=True,
            text=True,
        )
        if comp_drv.returncode != 0:
            raise VerificationBuildError(f"Failed to compile driver {driver_c}:\n{comp_drv.stderr}")

        # 2. Float reference binary
        float_cap_c = os.path.join(vdir, "ff_float_capture.c")
        with open(float_cap_c, "w", encoding="utf-8") as f:
            f.write(BridgeEmitter(project, plan).emit_float_capture_c())
        ref_bin = os.path.join(vdir, "verify_float")
        comp_ref = subprocess.run(
            [
                "clang",
                "-O2",
                "-std=c11",
                *orig_incs,
                *def_flags,
                *project.source_files,
                float_cap_c,
                driver_o,
                "-lm",
                "-o",
                ref_bin,
            ],
            capture_output=True,
            text=True,
        )
        if comp_ref.returncode != 0:
            raise VerificationBuildError(f"Failed to compile float reference:\n{comp_ref.stderr}")

        ref_data, float_ms = _run_timed_bin(ref_bin, "FF_BRIDGE_OUT", os.path.join(vdir, "ref.json"))
        ref_vals: List[float] = [float(x) for x in ref_data["values"]]

        # 3. Scalar fixed-point binary (with overflow tracking)
        scalar_bin = os.path.join(vdir, "verify_scalar")
        comp_scalar = subprocess.run(
            [
                "clang",
                "-O2",
                "-std=c11",
                "-DFF_BACKEND_SCALAR",
                "-DFF_TRACK_OVERFLOW",
                "-I",
                out_dir,
                *def_flags,
                *emit_res.c_files,
                emit_res.bridge_c,
                driver_o,
                "-lm",
                "-o",
                scalar_bin,
            ],
            capture_output=True,
            text=True,
        )
        if comp_scalar.returncode != 0:
            raise VerificationBuildError(f"Failed to compile scalar fixed-point:\n{comp_scalar.stderr}")

        scalar_data, scalar_ms = _run_timed_bin(scalar_bin, "FF_BRIDGE_OUT", os.path.join(vdir, "scalar.json"))
        scalar_raw: List[int] = [int(x) for x in scalar_data["raw_outputs"]]
        scalar_vals: List[float] = [float(x) for x in scalar_data["values"]]
        overflow_count = int(scalar_data.get("overflow_count", 0))

        # 4. Native SIMD binary + cross-target compile checks
        arch = platform.machine().lower()
        sys_name = platform.system().lower()
        if arch in ("arm64", "aarch64"):
            simd_backend = "neon"
            simd_flags = ["-DFF_BACKEND_NEON"]
        elif arch in ("x86_64", "amd64"):
            simd_backend = "avx2"
            simd_flags = ["-DFF_BACKEND_AVX2", "-mavx2"]
        else:
            simd_backend = "scalar"
            simd_flags = ["-DFF_BACKEND_SCALAR"]

        simd_bin = os.path.join(vdir, "verify_simd")
        comp_simd = subprocess.run(
            [
                "clang",
                "-O2",
                "-std=c11",
                *simd_flags,
                "-I",
                out_dir,
                *def_flags,
                *emit_res.c_files,
                emit_res.bridge_c,
                driver_o,
                "-lm",
                "-o",
                simd_bin,
            ],
            capture_output=True,
            text=True,
        )
        if comp_simd.returncode != 0:
            raise VerificationBuildError(f"Failed to compile {simd_backend} fixed-point:\n{comp_simd.stderr}")

        simd_data, simd_ms = _run_timed_bin(simd_bin, "FF_BRIDGE_OUT", os.path.join(vdir, "simd.json"))
        simd_raw: List[int] = [int(x) for x in simd_data["raw_outputs"]]

        # Cross-target compile verification
        if simd_backend == "neon":
            neon_compile_ok = True
            avx2_target = "x86_64-apple-darwin" if sys_name == "darwin" else "x86_64-linux-gnu"
            avx2_compile_ok = _check_cross_compile(
                emit_res.c_files, out_dir, ["--target=" + avx2_target, "-mavx2", "-DFF_BACKEND_AVX2"]
            )
        elif simd_backend == "avx2":
            avx2_compile_ok = True
            neon_target = "arm64-apple-darwin" if sys_name == "darwin" else "aarch64-linux-gnu"
            neon_compile_ok = _check_cross_compile(
                emit_res.c_files, out_dir, ["--target=" + neon_target, "-DFF_BACKEND_NEON"]
            )
        else:
            neon_compile_ok = False
            avx2_compile_ok = False

    # 5. Compute error & exactness metrics
    if len(ref_vals) != len(scalar_vals) or len(scalar_raw) != len(simd_raw):
        raise VerificationBuildError(
            f"Sample count mismatch: float={len(ref_vals)}, scalar={len(scalar_vals)}, simd={len(simd_raw)}"
        )

    n_samples = len(ref_vals)
    sig_pow = 0.0
    err_pow = 0.0
    max_err = 0.0
    for rv, sv in zip(ref_vals, scalar_vals):
        diff = abs(rv - sv)
        if diff > max_err:
            max_err = diff
        sig_pow += rv * rv
        err_pow += diff * diff

    rms_err = math.sqrt(err_pow / n_samples) if n_samples > 0 else 0.0
    if err_pow == 0.0:
        sqnr_db = 140.0
    elif sig_pow == 0.0:
        sqnr_db = 0.0
    else:
        sqnr_db = 10.0 * math.log10(sig_pow / err_pow)

    simd_max_int_diff = 0
    for a, b in zip(scalar_raw, simd_raw):
        d = abs(a - b)
        if d > simd_max_int_diff:
            simd_max_int_diff = d
    simd_bit_exact = simd_max_int_diff == 0

    reasons: List[str] = []
    if not simd_bit_exact:
        reasons.append(f"SIMD ({simd_backend}) diverges from scalar by {simd_max_int_diff} LSB")
    if overflow_count > max_overflows:
        reasons.append(f"Overflow count {overflow_count} exceeds max {max_overflows}")
    if sqnr_db < min_sqnr_db:
        reasons.append(f"SQNR {sqnr_db:.2f} dB below minimum {min_sqnr_db:.2f} dB")
    if max_abs_err is not None and max_err > max_abs_err:
        reasons.append(f"Max abs error {max_err:.6g} exceeds limit {max_abs_err:.6g}")
    if not avx2_compile_ok:
        reasons.append("AVX2 cross-target compilation failed")
    if not neon_compile_ok:
        reasons.append("NEON compilation failed")

    passed = len(reasons) == 0
    return VerifyResult(
        passed=passed,
        sample_count=n_samples,
        sqnr_db=sqnr_db,
        max_abs_error=max_err,
        rms_error=rms_err,
        overflow_count=overflow_count,
        simd_backend=simd_backend,
        simd_bit_exact=simd_bit_exact,
        simd_max_int_diff=simd_max_int_diff,
        neon_compile_ok=neon_compile_ok,
        avx2_compile_ok=avx2_compile_ok,
        float_time_ms=float_ms,
        scalar_time_ms=scalar_ms,
        simd_time_ms=simd_ms,
        reasons=reasons,
    )
