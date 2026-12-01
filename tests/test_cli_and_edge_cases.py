from __future__ import annotations

from contextlib import redirect_stdout
import io
import json
import os
import re
import subprocess
import tempfile
import unittest

from ff_cvter.cli import main as cli_main

ROOT = os.path.dirname(os.path.dirname(os.path.realpath(__file__)))
AUDIO_DIR = os.path.join(ROOT, "examples", "audio_chain")
AUDIO_SRCS = [
    os.path.join(AUDIO_DIR, "fir_filter.c"),
    os.path.join(AUDIO_DIR, "biquad_eq.c"),
    os.path.join(AUDIO_DIR, "gain_mix.c"),
    os.path.join(AUDIO_DIR, "audio_pipeline.c"),
]
AUDIO_DRIVER = os.path.join(AUDIO_DIR, "driver.c")


def _run_cli_json(argv: list[str]) -> tuple[int, dict]:
    buf = io.StringIO()
    with redirect_stdout(buf):
        rc = cli_main(argv)
    return rc, json.loads(buf.getvalue())


class TestCliAndEdgeCases(unittest.TestCase):
    def test_staged_cli_analyze_profile_convert_verify(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            prof_json = os.path.join(td, "profile.json")
            out_dir = os.path.join(td, "fixed_out")

            rc, an = _run_cli_json(["analyze", *AUDIO_SRCS, "-I", AUDIO_DIR, "--json"])
            self.assertEqual(rc, 0)
            self.assertIn("FirFilter", an["structs"])
            self.assertIn("audio_pipeline_process", an["functions"])
            self.assertIn("fir_process_block", an["functions"]["audio_pipeline_process"]["calls"])

            rc, pr = _run_cli_json(
                ["profile", *AUDIO_SRCS, "-I", AUDIO_DIR, "--driver", AUDIO_DRIVER, "--out", prof_json, "--json"]
            )
            self.assertEqual(rc, 0)
            self.assertTrue(os.path.exists(prof_json))
            self.assertGreater(len(pr), 10)

            rc, cv = _run_cli_json(
                [
                    "convert",
                    *AUDIO_SRCS,
                    "-I",
                    AUDIO_DIR,
                    "--profile",
                    prof_json,
                    "--policy",
                    "q31",
                    "--backend",
                    "auto",
                    "--out",
                    out_dir,
                    "--json",
                ]
            )
            self.assertEqual(rc, 0)
            self.assertTrue(os.path.exists(os.path.join(out_dir, "manifest.json")))
            self.assertGreaterEqual(len(cv["vectorized_loops"]), 1)

            rc, vf = _run_cli_json(
                [
                    "verify",
                    *AUDIO_SRCS,
                    "-I",
                    AUDIO_DIR,
                    "--fixed-dir",
                    out_dir,
                    "--driver",
                    AUDIO_DRIVER,
                    "--min-sqnr",
                    "80.0",
                    "--max-overflows",
                    "0",
                    "--json",
                ]
            )
            self.assertEqual(rc, 0, msg=json.dumps(vf, indent=2))
            self.assertTrue(vf["passed"])
            self.assertGreaterEqual(vf["sqnr_db"], 80.0)
            self.assertTrue(vf["simd_bit_exact"])

    def test_convert_no_bridge_omits_bridge_files(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            out_dir = os.path.join(td, "fixed_nobridge")
            rc, cv = _run_cli_json(
                [
                    "convert",
                    *AUDIO_SRCS,
                    "-I",
                    AUDIO_DIR,
                    "--driver",
                    AUDIO_DRIVER,
                    "--policy",
                    "q31",
                    "--no-bridge",
                    "--out",
                    out_dir,
                    "--json",
                ]
            )
            self.assertEqual(rc, 0, msg=json.dumps(cv, indent=2))
            files = set(os.listdir(out_dir))
            self.assertFalse(any("ff_bridge" in f for f in files), msg=f"Unexpected bridge files: {files}")
            for cfile in ("fir_filter.c", "biquad_eq.c", "gain_mix.c", "audio_pipeline.c"):
                comp = subprocess.run(
                    ["clang", "-O2", "-std=c11", "-c", "-I", out_dir, os.path.join(out_dir, cfile), "-o", os.path.join(td, cfile + ".o")],
                    capture_output=True,
                    text=True,
                )
                self.assertEqual(comp.returncode, 0, msg=comp.stderr)

    def test_auto_refine_promotes_q15_to_meet_sqnr(self) -> None:
        mlp_dir = os.path.join(ROOT, "examples", "tiny_mlp")
        mlp_srcs = [
            os.path.join(mlp_dir, "nn_layers.c"),
            os.path.join(mlp_dir, "mlp_model.c"),
        ]
        with tempfile.TemporaryDirectory() as out_dir:
            rc, data = _run_cli_json(
                [
                    "run",
                    *mlp_srcs,
                    "-I",
                    mlp_dir,
                    "--driver",
                    os.path.join(mlp_dir, "driver.c"),
                    "--policy",
                    "q15",
                    "--backend",
                    "auto",
                    "--min-sqnr",
                    "75.0",
                    "--max-overflows",
                    "0",
                    "--auto-refine",
                    "--out",
                    out_dir,
                    "--json",
                ]
            )
            self.assertEqual(rc, 0, msg=json.dumps(data, indent=2))
            self.assertTrue(data["verification"]["passed"])
            self.assertGreaterEqual(len(data["refinements"]), 1)
            self.assertIn("promoted_16_to_32_bits", data["refinements"])

    def test_all_simd_patterns_odd_length_bit_exact(self) -> None:
        src_h = """#ifndef ALL_SIMD_H
#define ALL_SIMD_H
float run_all_simd_ops(const float *a, const float *b, float *out, int n, float gain, float lo, float hi);
#endif
"""
        src_c = """#include "all_simd.h"
#include <math.h>

float run_all_simd_ops(const float *a, const float *b, float *out, int n, float gain, float lo, float hi) {
    float t1[64], t2[64], t3[64], t4[64];
    for (int i = 0; i < n; i++) {
        t1[i] = a[i] * gain;
    }
    for (int i = 0; i < n; i++) {
        t2[i] = t1[i] + b[i];
    }
    for (int i = 0; i < n; i++) {
        t3[i] = a[i] - b[i];
    }
    for (int i = 0; i < n; i++) {
        t4[i] = t2[i] * t3[i];
    }
    for (int i = 0; i < n; i++) {
        out[i] = fminf(fmaxf(t4[i], lo), hi);
    }
    for (int i = 0; i < n; i++) {
        out[i] += gain * t1[i];
    }
    float acc = 0.0f;
    for (int i = 0; i < n; i++) {
        acc += out[i] * b[i];
    }
    return acc;
}
"""
        drv_c = """#include <stdio.h>
#include <math.h>
#include "all_simd.h"

int main(void) {
    float a[37], b[37], out[37];
    for (int k = 0; k < 10; k++) {
        for (int i = 0; i < 37; i++) {
            float x = 0.15f * (float)(i + 1) + 0.3f * (float)k;
            a[i] = 0.6f * sinf(x);
            b[i] = 0.5f * cosf(1.3f * x);
        }
        float dot = run_all_simd_ops(a, b, out, 37, 0.75f, -0.4f, 0.45f);
        printf("%.9g\\n", (double)dot);
        for (int i = 0; i < 37; i++) {
            printf("%.9g\\n", (double)out[i]);
        }
    }
    return 0;
}
"""
        with tempfile.TemporaryDirectory() as td:
            src_dir = os.path.join(td, "src")
            out_dir = os.path.join(td, "out")
            os.makedirs(src_dir)
            for name, txt in (("all_simd.h", src_h), ("all_simd.c", src_c), ("driver.c", drv_c)):
                with open(os.path.join(src_dir, name), "w", encoding="utf-8") as f:
                    f.write(txt)

            rc, data = _run_cli_json(
                [
                    "run",
                    os.path.join(src_dir, "all_simd.c"),
                    "-I",
                    src_dir,
                    "--driver",
                    os.path.join(src_dir, "driver.c"),
                    "--policy",
                    "q31",
                    "--backend",
                    "auto",
                    "--min-sqnr",
                    "80.0",
                    "--max-overflows",
                    "0",
                    "--out",
                    out_dir,
                    "--json",
                ]
            )
            self.assertEqual(rc, 0, msg=json.dumps(data, indent=2))
            v = data["verification"]
            self.assertTrue(v["passed"])
            self.assertTrue(v["simd_bit_exact"])
            self.assertEqual(v["simd_max_int_diff"], 0)
            self.assertEqual(v["overflow_count"], 0)
            pats = {lp["pattern"] for lp in data["vectorized_loops"]}
            for expected in ("vscale", "vadd", "vsub", "vmul", "vclamp", "vaxpy", "dot"):
                self.assertIn(expected, pats, msg=f"Missing SIMD pattern {expected} in {pats}")

    def test_c99_edge_cases_static_globals_ternary_casts(self) -> None:
        src_h = """#ifndef C99_EDGE_H
#define C99_EDGE_H
float eval_edge_kernel(float x, int mode);
#endif
"""
        src_c = """#include "c99_edge.h"
#include <math.h>

static const float LUT[4] = { 0.125f, 0.375f, 0.625f, 0.875f };

float eval_edge_kernel(float x, int mode) {
    float shaped = (x >= 0.0f) ? (sqrtf(x + 0.25f) - 0.5f) : (-0.5f * x);
    int idx = (int)floorf(fabsf(x) * 2.0f);
    if (idx < 0) idx = 0;
    if (idx > 3) idx = 3;
    float base = LUT[idx];
    float acc = base + shaped;

    switch (mode) {
        case 0:
            acc += 0.1f * (float)(idx + 1);
            break;
        case 1:
            acc -= 0.05f * ceilf(shaped * 2.0f);
            break;
        default:
            acc *= 0.8f;
            break;
    }

    int steps = 2;
    do {
        acc = 0.9f * acc + 0.02f * shaped;
        steps--;
    } while (steps > 0);

    return acc;
}
"""
        drv_c = """#include <stdio.h>
#include "c99_edge.h"

int main(void) {
    for (int i = -15; i <= 15; i++) {
        float x = 0.08f * (float)i;
        for (int m = 0; m < 3; m++) {
            printf("%.9g\\n", (double)eval_edge_kernel(x, m));
        }
    }
    return 0;
}
"""
        with tempfile.TemporaryDirectory() as td:
            src_dir = os.path.join(td, "src")
            out_dir = os.path.join(td, "out")
            os.makedirs(src_dir)
            for name, txt in (("c99_edge.h", src_h), ("c99_edge.c", src_c), ("driver.c", drv_c)):
                with open(os.path.join(src_dir, name), "w", encoding="utf-8") as f:
                    f.write(txt)

            rc, data = _run_cli_json(
                [
                    "run",
                    os.path.join(src_dir, "c99_edge.c"),
                    "-I",
                    src_dir,
                    "--driver",
                    os.path.join(src_dir, "driver.c"),
                    "--policy",
                    "q31",
                    "--backend",
                    "auto",
                    "--min-sqnr",
                    "75.0",
                    "--max-overflows",
                    "0",
                    "--out",
                    out_dir,
                    "--json",
                ]
            )
            self.assertEqual(rc, 0, msg=json.dumps(data, indent=2))
            with open(os.path.join(out_dir, "c99_edge.c"), "r", encoding="utf-8") as f:
                code = f.read()
            self.assertIsNone(
                re.search(r"\b(float|double|sqrtf|floorf|ceilf|fabsf)\b", code),
                msg=f"Unexpected float token:\n{code}",
            )
            self.assertEqual(data["verification"]["overflow_count"], 0)


if __name__ == "__main__":
    unittest.main()
