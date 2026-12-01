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
MLP_DIR = os.path.join(ROOT, "examples", "tiny_mlp")
SRCS = [
    os.path.join(MLP_DIR, "nn_layers.c"),
    os.path.join(MLP_DIR, "mlp_model.c"),
]
DRIVER = os.path.join(MLP_DIR, "driver.c")


class TestTinyMlp(unittest.TestCase):
    def _run_mlp(self, policy: str, min_sqnr: float) -> dict:
        with tempfile.TemporaryDirectory() as out_dir:
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = cli_main(
                    [
                        "run",
                        *SRCS,
                        "-I",
                        MLP_DIR,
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

            for fname in ("nn_layers.c", "nn_layers.h", "mlp_model.c", "mlp_model.h"):
                with open(os.path.join(out_dir, fname), "r", encoding="utf-8") as f:
                    code = f.read()
                self.assertIsNone(
                    re.search(r"\b(float|double|sqrtf|expf|sinf|cosf|fmaxf|fminf)\b", code),
                    msg=f"Unexpected floating-point token in {fname}:\n{code}",
                )
            return data

    def test_tiny_mlp_q31(self) -> None:
        data = self._run_mlp("q31", min_sqnr=80.0)
        v = data["verification"]
        self.assertTrue(v["passed"])
        self.assertTrue(v["simd_bit_exact"])
        self.assertEqual(v["overflow_count"], 0)
        self.assertTrue(v["neon_compile_ok"])
        self.assertTrue(v["avx2_compile_ok"])
        pats = {lp["pattern"] for lp in data["vectorized_loops"]}
        self.assertIn("dot", pats)
        self.assertIn("vclamp", pats)
        self.assertIn("vaxpy", pats)

    def test_tiny_mlp_audio_mixed(self) -> None:
        data = self._run_mlp("audio-mixed", min_sqnr=60.0)
        v = data["verification"]
        self.assertTrue(v["passed"])
        self.assertTrue(v["simd_bit_exact"])
        self.assertEqual(v["overflow_count"], 0)
        pats = {lp["pattern"] for lp in data["vectorized_loops"]}
        self.assertIn("dot", pats)
        self.assertIn("vclamp", pats)
        self.assertIn("vaxpy", pats)

    def test_tiny_mlp_q15(self) -> None:
        data = self._run_mlp("q15", min_sqnr=30.0)
        v = data["verification"]
        self.assertTrue(v["passed"])
        self.assertTrue(v["simd_bit_exact"])
        self.assertEqual(v["overflow_count"], 0)


if __name__ == "__main__":
    unittest.main()
