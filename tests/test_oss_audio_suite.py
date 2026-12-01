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
EXAMPLES = os.path.join(ROOT, "examples")

_FLOAT_TOKEN_RE = re.compile(
    r"\b(float|double|sin|sinf|cos|cosf|tan|tanf|atan|atanf|atan2|atan2f|"
    r"exp|expf|log|logf|log10|log10f|pow|powf|sqrt|sqrtf|fabs|fabsf)\b"
)


class TestOssAudioSuite(unittest.TestCase):
    def _run_oss(
        self,
        sub_dir: str,
        src_files: list[str],
        policy: str,
        min_sqnr: float,
        defines: list[str] | None = None,
    ) -> dict:
        pkg_dir = os.path.join(EXAMPLES, sub_dir)
        srcs = [os.path.join(pkg_dir, s) for s in src_files]
        drv = os.path.join(pkg_dir, "driver.c")
        with tempfile.TemporaryDirectory() as out_dir:
            argv = [
                "run",
                *srcs,
                "-I",
                pkg_dir,
                "--driver",
                drv,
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
            for d in defines or []:
                argv.extend(["-D", d])

            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = cli_main(argv)
            data = json.loads(buf.getvalue())
            self.assertEqual(rc, 0, msg=f"CLI failed ({sub_dir}/{policy}): {json.dumps(data, indent=2)}")

            for fname in os.listdir(out_dir):
                if fname.startswith("ff_") or fname == "manifest.json":
                    continue
                if fname.endswith((".c", ".h")):
                    with open(os.path.join(out_dir, fname), "r", encoding="utf-8") as f:
                        code = f.read()
                    self.assertIsNone(
                        _FLOAT_TOKEN_RE.search(code),
                        msg=f"Unexpected floating-point token in {sub_dir}/{fname}:\n{code}",
                    )
            return data

    def test_oss_dbry_biquad_float_and_double(self) -> None:
        for policy, min_sqnr, defs in (
            ("q31", 80.0, []),
            ("audio-mixed", 60.0, []),
            ("q31", 80.0, ["PATH_WIDTH=64"]),
        ):
            data = self._run_oss("oss_dbry_biquad", ["biquad.c"], policy, min_sqnr, defs)
            v = data["verification"]
            self.assertTrue(v["passed"])
            self.assertEqual(v["overflow_count"], 0)
            self.assertTrue(v["simd_bit_exact"])
            self.assertTrue(v["neon_compile_ok"])
            self.assertTrue(v["avx2_compile_ok"])

    def test_oss_verblib_reverb_q31_and_mixed(self) -> None:
        for policy, min_sqnr in (("q31", 80.0), ("audio-mixed", 60.0)):
            data = self._run_oss("oss_verblib", ["verblib.c"], policy, min_sqnr)
            v = data["verification"]
            self.assertTrue(v["passed"])
            self.assertEqual(v["overflow_count"], 0)
            self.assertTrue(v["simd_bit_exact"])
            self.assertTrue(v["neon_compile_ok"])
            self.assertTrue(v["avx2_compile_ok"])

    def test_oss_rnnoise_lpc_and_pitch_q31_and_mixed(self) -> None:
        for policy, min_sqnr in (("q31", 80.0), ("audio-mixed", 60.0)):
            data = self._run_oss("oss_rnnoise_lpc", ["celt_lpc.c", "pitch.c"], policy, min_sqnr)
            v = data["verification"]
            self.assertTrue(v["passed"])
            self.assertEqual(v["overflow_count"], 0)
            self.assertTrue(v["simd_bit_exact"])
            self.assertTrue(v["neon_compile_ok"])
            self.assertTrue(v["avx2_compile_ok"])
            pats = {lp["pattern"] for lp in data["vectorized_loops"]}
            self.assertIn("dot", pats)

    def test_oss_ooura_fft4g_q31_and_mixed(self) -> None:
        for policy, min_sqnr in (("q31", 80.0), ("audio-mixed", 60.0)):
            data = self._run_oss("oss_ooura_fft", ["fft4g.c"], policy, min_sqnr)
            v = data["verification"]
            self.assertTrue(v["passed"])
            self.assertEqual(v["overflow_count"], 0)
            self.assertTrue(v["simd_bit_exact"])
            self.assertTrue(v["neon_compile_ok"])
            self.assertTrue(v["avx2_compile_ok"])


if __name__ == "__main__":
    unittest.main()
