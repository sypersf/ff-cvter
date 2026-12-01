from __future__ import annotations

from contextlib import redirect_stdout
import io
import json
import os
import re
import tempfile
import unittest

from ff_cvter.cli import main as cli_main

ROOT = os.path.dirname(os.path.dirname(os.path.realpath(__file__)))
OSS_DIR = os.path.join(ROOT, "examples", "oss_sndfilter")
BIQUAD_C = os.path.join(OSS_DIR, "biquad.c")
COMP_C = os.path.join(OSS_DIR, "compressor.c")
DRIVER_C = os.path.join(OSS_DIR, "driver.c")


class TestOssSndfilter(unittest.TestCase):
    def _run_oss(self, srcs, policy: str, min_sqnr: float, driver: str = DRIVER_C, max_overflows: int = 0) -> dict:
        with tempfile.TemporaryDirectory() as out_dir:
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = cli_main(
                    [
                        "run",
                        *srcs,
                        "-I",
                        OSS_DIR,
                        "--driver",
                        driver,
                        "--policy",
                        policy,
                        "--backend",
                        "auto",
                        "--min-sqnr",
                        str(min_sqnr),
                        "--max-overflows",
                        str(max_overflows),
                        "--out",
                        out_dir,
                        "--json",
                    ]
                )
            data = json.loads(buf.getvalue())
            self.assertEqual(rc, 0, msg=f"CLI failed ({policy}): {json.dumps(data, indent=2)}")

            for fname in os.listdir(out_dir):
                if fname.startswith("ff_") or fname == "manifest.json":
                    continue
                if fname.endswith((".c", ".h")):
                    with open(os.path.join(out_dir, fname), "r", encoding="utf-8") as f:
                        code = f.read()
                    self.assertIsNone(
                        re.search(
                            r"\b(float|double|fabsf|sqrtf|log10f|sinf|cosf|tanhf|asinf|acosf|atanf|atan2f|powf|expf|fmaxf|fminf|isnan|isinf)\b",
                            code,
                        ),
                        msg=f"Unexpected float token in {fname}:\n{code}",
                    )
            return data

    def test_unmodified_oss_biquad_isolated_q31(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            drv = os.path.join(td, "biquad_drv.c")
            with open(drv, "w", encoding="utf-8") as f:
                f.write(
                    """#include <stdio.h>
#include <math.h>
#include "biquad.h"

int main(void) {
    sf_biquad_state_st hpf, peak, lpf;
    sf_highpass(&hpf, 48000, 80.0f, 0.707f);
    sf_peaking(&peak, 48000, 1200.0f, 1.5f, 3.0f);
    sf_lowpass(&lpf, 48000, 8000.0f, 0.707f);
    sf_sample_st in[64], t1[64], t2[64], out[64];
    for (int c = 0; c < 16; c++) {
        for (int i = 0; i < 64; i++) {
            float t = (float)(c * 64 + i) / 48000.0f;
            in[i].L = 0.5f * sinf(2.0f * 3.14159265f * 440.0f * t) + 0.25f * sinf(2.0f * 3.14159265f * 3000.0f * t);
            in[i].R = 0.4f * cosf(2.0f * 3.14159265f * 880.0f * t) - 0.2f * sinf(2.0f * 3.14159265f * 6000.0f * t);
        }
        sf_biquad_process(&hpf, 64, in, t1);
        sf_biquad_process(&peak, 64, t1, t2);
        sf_biquad_process(&lpf, 64, t2, out);
        for (int i = 0; i < 64; i++) {
            printf("%.9g %.9g\\n", (double)out[i].L, (double)out[i].R);
        }
    }
    return 0;
}
"""
                )
            data = self._run_oss([BIQUAD_C], policy="q31", min_sqnr=80.0, driver=drv, max_overflows=0)
            v = data["verification"]
            self.assertTrue(v["passed"])
            self.assertTrue(v["simd_bit_exact"])
            self.assertEqual(v["overflow_count"], 0)
            self.assertTrue(v["neon_compile_ok"])
            self.assertTrue(v["avx2_compile_ok"])

    def test_unmodified_oss_biquad_and_compressor_q31(self) -> None:
        # Upstream compressor.c divides compgain / 0.0f on chunk 0 and catches Inf via fixf().
        data = self._run_oss([BIQUAD_C, COMP_C], policy="q31", min_sqnr=80.0, max_overflows=1)
        v = data["verification"]
        self.assertTrue(v["passed"])
        self.assertTrue(v["simd_bit_exact"])
        self.assertEqual(v["overflow_count"], 1)
        self.assertTrue(v["neon_compile_ok"])
        self.assertTrue(v["avx2_compile_ok"])

    def test_unmodified_oss_biquad_and_compressor_audio_mixed(self) -> None:
        data = self._run_oss([BIQUAD_C, COMP_C], policy="audio-mixed", min_sqnr=60.0, max_overflows=1)
        v = data["verification"]
        self.assertTrue(v["passed"])
        self.assertTrue(v["simd_bit_exact"])
        self.assertEqual(v["overflow_count"], 1)
        self.assertTrue(v["neon_compile_ok"])
        self.assertTrue(v["avx2_compile_ok"])


if __name__ == "__main__":
    unittest.main()
