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
STFT_DIR = os.path.join(ROOT, "examples", "stft_audio_dsp")
STFT_SRCS = [
    os.path.join(STFT_DIR, "fft_radix2.c"),
    os.path.join(STFT_DIR, "pre_filter.c"),
    os.path.join(STFT_DIR, "spectral_proc.c"),
    os.path.join(STFT_DIR, "post_dynamics.c"),
    os.path.join(STFT_DIR, "stft_engine.c"),
]
STFT_DRIVER = os.path.join(STFT_DIR, "driver.c")

_FFT_DRIVER = """
#include "fft_radix2.h"
#include <math.h>

int main(void) {
    FftPlan plan;
    fft_init(&plan, FFT_SIZE);

    float re[FFT_SIZE];
    float im[FFT_SIZE];
    for (int i = 0; i < FFT_SIZE; i++) {
        float t = (float)i / (float)FFT_SIZE;
        re[i] = 0.6f * sinf(2.0f * 3.14159265f * 5.0f * t)
              + 0.3f * cosf(2.0f * 3.14159265f * 19.0f * t);
        im[i] = 0.0f;
    }
    fft_forward(&plan, re, im, FFT_SIZE);
    fft_inverse(&plan, re, im, FFT_SIZE);
    return 0;
}
"""


class TestStftAndFft(unittest.TestCase):
    def _run_cli(self, srcs, inc_dir, driver, policy: str, min_sqnr: float) -> dict:
        with tempfile.TemporaryDirectory() as out_dir:
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = cli_main(
                    [
                        "run",
                        *srcs,
                        "-I",
                        inc_dir,
                        "--driver",
                        driver,
                        "--policy",
                        policy,
                        "--backend",
                        "auto",
                        "--min-sqnr",
                        str(min_sqnr),
                        "--out",
                        out_dir,
                        "--json",
                    ]
                )
            data = json.loads(buf.getvalue())
            self.assertEqual(rc, 0, msg=f"CLI failed ({policy}): {json.dumps(data, indent=2)}")

            for path in data.get("vectorized_loops", []):
                _ = path
            for fname in os.listdir(out_dir):
                if fname.startswith("ff_") or fname == "manifest.json":
                    continue
                if fname.endswith((".c", ".h")):
                    with open(os.path.join(out_dir, fname), "r", encoding="utf-8") as f:
                        code = f.read()
                    self.assertIsNone(
                        re.search(r"\b(float|double|fabsf|sqrtf|log10f|sinf|cosf|tanhf|fmaxf|fminf)\b", code),
                        msg=f"Unexpected float token in {fname}:\n{code}",
                    )
            return data

    def test_fft_roundtrip_audio_mixed_and_q31(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            drv = os.path.join(tmp, "fft_driver.c")
            with open(drv, "w", encoding="utf-8") as f:
                f.write(_FFT_DRIVER)
            fft_src = [os.path.join(STFT_DIR, "fft_radix2.c")]

            d_mixed = self._run_cli(fft_src, STFT_DIR, drv, "audio-mixed", min_sqnr=70.0)
            v_m = d_mixed["verification"]
            self.assertTrue(v_m["passed"])
            self.assertTrue(v_m["simd_bit_exact"])
            self.assertEqual(v_m["overflow_count"], 0)
            pats_m = {x["pattern"] for x in d_mixed["vectorized_loops"]}
            self.assertTrue({"butterfly", "vscale"}.issubset(pats_m))

            d_q31 = self._run_cli(fft_src, STFT_DIR, drv, "q31", min_sqnr=100.0)
            v_31 = d_q31["verification"]
            self.assertTrue(v_31["passed"])
            self.assertTrue(v_31["simd_bit_exact"])
            self.assertEqual(v_31["overflow_count"], 0)

    def test_stft_audio_dsp_audio_mixed_and_q31(self) -> None:
        d_mixed = self._run_cli(STFT_SRCS, STFT_DIR, STFT_DRIVER, "audio-mixed", min_sqnr=60.0)
        vm = d_mixed["verification"]
        self.assertTrue(vm["passed"])
        self.assertTrue(vm["simd_bit_exact"])
        self.assertEqual(vm["simd_max_int_diff"], 0)
        self.assertEqual(vm["overflow_count"], 0)
        self.assertTrue(vm["neon_compile_ok"])
        self.assertTrue(vm["avx2_compile_ok"])
        pats_m = {x["pattern"] for x in d_mixed["vectorized_loops"]}
        self.assertTrue({"butterfly", "dot_rev", "vmul", "vscale", "vadd", "vclamp", "dot"}.issubset(pats_m))

        d_q31 = self._run_cli(STFT_SRCS, STFT_DIR, STFT_DRIVER, "q31", min_sqnr=90.0)
        v31 = d_q31["verification"]
        self.assertTrue(v31["passed"])
        self.assertTrue(v31["simd_bit_exact"])
        self.assertEqual(v31["overflow_count"], 0)


if __name__ == "__main__":
    unittest.main()
