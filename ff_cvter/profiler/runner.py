from __future__ import annotations

import os
import subprocess
import tempfile
from typing import Iterable, Optional

from ff_cvter.ir.nodes import ProjectIR, has_nan_inf_guards
from ff_cvter.profiler.instrument import (
    ProfileData,
    collect_static_global_stats,
    emit_instrumented_project,
)


class ProfileRunError(RuntimeError):
    """Raised when compiling or running the instrumented profiling executable fails."""


def run_profile(
    project: ProjectIR,
    driver_c: str,
    work_dir: Optional[str] = None,
    include_dirs: Iterable[str] = (),
    defines: Iterable[str] = (),
    allow_nan_inf: bool = False,
) -> ProfileData:
    """Instrument project, compile with driver_c, execute, and return merged ProfileData."""
    driver_real = os.path.realpath(driver_c)
    if not os.path.exists(driver_real):
        raise FileNotFoundError(f"Driver source not found: {driver_c}")

    cleanup_dir: Optional[tempfile.TemporaryDirectory] = None
    if work_dir is None:
        cleanup_dir = tempfile.TemporaryDirectory(prefix="ff_cvter_prof_")
        inst_dir = cleanup_dir.name
    else:
        inst_dir = os.path.realpath(work_dir)
        os.makedirs(inst_dir, exist_ok=True)

    try:
        c_files = emit_instrumented_project(project, inst_dir)
        exe_path = os.path.join(inst_dir, "ff_profile_bin")
        prof_json = os.path.join(inst_dir, "profile.json")

        inc_flags = ["-I", inst_dir]
        for d in include_dirs:
            inc_flags.extend(["-I", os.path.realpath(d)])
        inc_flags.extend(["-I", os.path.dirname(driver_real)])
        def_flags = [f"-D{d}" for d in defines]

        compile_cmd = [
            "clang",
            "-O2",
            "-std=c11",
            *inc_flags,
            *def_flags,
            *c_files,
            driver_real,
            "-lm",
            "-o",
            exe_path,
        ]
        comp = subprocess.run(compile_cmd, capture_output=True, text=True)
        if comp.returncode != 0:
            raise ProfileRunError(f"Failed to compile instrumented project:\n{comp.stderr}")

        env = os.environ.copy()
        env["FF_PROFILE_OUT"] = prof_json
        run = subprocess.run([exe_path], env=env, capture_output=True, text=True)
        if run.returncode != 0:
            raise ProfileRunError(
                f"Instrumented profiling binary failed (exit {run.returncode}):\n{run.stderr}\n{run.stdout}"
            )

        if not os.path.exists(prof_json):
            raise ProfileRunError("Profiling binary exited 0 but did not write profile.json")

        profile = ProfileData.from_json_file(prof_json)
        # Merge static initializer stats for global arrays/constants
        for vid, st in collect_static_global_stats(project).items():
            if vid in profile.stats:
                profile.stats[vid] = profile.stats[vid].merge(st)
            else:
                profile.stats[vid] = st

        guarded = allow_nan_inf or has_nan_inf_guards(project)
        nan_hits = [
            f"{vid} ({st.nan_inf})"
            for vid, st in profile.stats.items()
            if st.nan_inf > 0 and (not guarded or st.count == 0)
        ]
        if nan_hits:
            raise ProfileRunError(f"NaN/Inf observed during float profiling: {', '.join(nan_hits)}")

        return profile
    finally:
        if cleanup_dir is not None:
            cleanup_dir.cleanup()
