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
IMG_DIR = os.path.join(ROOT, "examples", "image_dsp")
SRCS = [
    os.path.join(IMG_DIR, "color_ops.c"),
    os.path.join(IMG_DIR, "sobel_filter.c"),
]
DRIVER = os.path.join(IMG_DIR, "driver.c")


class TestImageDsp(unittest.TestCase):
    def _run_image(self, policy: str, min_sqnr: float) -> dict:
        with tempfile.TemporaryDirectory() as out_dir:
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = cli_main(
                    [
                        "run",
                        *SRCS,
                        "-I",
                        IMG_DIR,
                        "--driver",
                        DRIVER,
                        "--policy",
                        policy,
                        "--backend",
                        "auto",
                        "--min-sqnr",
                        str(min_sqnr),
                        "--max-overflows",
                        "0",
                        "--out",
                        out_dir,
                        "--json",
                    ]
                )
            data = json.loads(buf.getvalue())
            self.assertEqual(rc, 0, msg=f"CLI failed ({policy}): {json.dumps(data, indent=2)}")

            for fname in ("color_ops.c", "color_ops.h", "sobel_filter.c", "sobel_filter.h"):
                with open(os.path.join(out_dir, fname), "r", encoding="utf-8") as f:
                    code = f.read()
                self.assertIsNone(
                    re.search(r"\b(float|double|powf|sqrtf|atan2f|floorf|ceilf|fmaxf|fminf)\b", code),
                    msg=f"Unexpected floating-point token in {fname}:\n{code}",
                )
            return data

    def test_image_dsp_q31(self) -> None:
        data = self._run_image("q31", min_sqnr=75.0)
        v = data["verification"]
        self.assertTrue(v["passed"])
        self.assertTrue(v["simd_bit_exact"])
        self.assertEqual(v["overflow_count"], 0)
        self.assertTrue(v["neon_compile_ok"])
        self.assertTrue(v["avx2_compile_ok"])
        pats = {lp["pattern"] for lp in data["vectorized_loops"]}
        self.assertIn("vscale", pats)
        self.assertIn("vadd", pats)
        self.assertIn("vsub", pats)

    def test_image_dsp_audio_mixed(self) -> None:
        data = self._run_image("audio-mixed", min_sqnr=55.0)
        v = data["verification"]
        self.assertTrue(v["passed"])
        self.assertTrue(v["simd_bit_exact"])
        self.assertEqual(v["overflow_count"], 0)
        self.assertTrue(v["neon_compile_ok"])
        self.assertTrue(v["avx2_compile_ok"])


if __name__ == "__main__":
    unittest.main()
