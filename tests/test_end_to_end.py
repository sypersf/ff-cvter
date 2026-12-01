from __future__ import annotations

import json
import os
import re
import tempfile
import unittest

from ff_cvter.cli import main as cli_main

ROOT = os.path.dirname(os.path.dirname(os.path.realpath(__file__)))
AUDIO_DIR = os.path.join(ROOT, "examples", "audio_chain")
SRCS = [
    os.path.join(AUDIO_DIR, "fir_filter.c"),
    os.path.join(AUDIO_DIR, "biquad_eq.c"),
    os.path.join(AUDIO_DIR, "gain_mix.c"),
    os.path.join(AUDIO_DIR, "audio_pipeline.c"),
]
DRIVER = os.path.join(AUDIO_DIR, "driver.c")


class TestEndToEndAudioChain(unittest.TestCase):
    def _run_pipeline(self, policy: str, min_sqnr: float, config_path: str = "") -> dict:
        with tempfile.TemporaryDirectory() as out_dir:
            argv = [
                "run",
                *SRCS,
                "-I",
                AUDIO_DIR,
                "--driver",
                DRIVER,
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
            if config_path:
                argv.extend(["--config", config_path])

            import io
            from contextlib import redirect_stdout

            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = cli_main(argv)
            data = json.loads(buf.getvalue())
            self.assertEqual(rc, 0, msg=f"CLI failed for {policy}: {json.dumps(data, indent=2)}")

            # Verify zero float/double leakage in generated core algorithm files
            for fname in ("fir_filter.c", "biquad_eq.c", "gain_mix.c", "audio_pipeline.c",
                          "fir_filter.h", "biquad_eq.h", "gain_mix.h", "audio_pipeline.h"):
                fpath = os.path.join(out_dir, fname)
                with open(fpath, "r", encoding="utf-8") as f:
                    code = f.read()
                self.assertIsNone(
                    re.search(r"\b(float|double|fabsf|sqrtf|log10f|fmaxf|fminf)\b", code),
                    msg=f"Unexpected floating-point token in {fname}:\n{code}",
                )
            return data

    def test_audio_mixed_policy_e2e(self) -> None:
        data = self._run_pipeline("audio-mixed", min_sqnr=60.0)
        ver = data["verification"]
        self.assertTrue(ver["passed"])
        self.assertTrue(ver["simd_bit_exact"])
        self.assertEqual(ver["simd_max_int_diff"], 0)
        self.assertEqual(ver["overflow_count"], 0)
        self.assertGreaterEqual(ver["sqnr_db"], 60.0)
        self.assertTrue(ver["avx2_compile_ok"])
        self.assertTrue(ver["neon_compile_ok"])

        patterns = {v["pattern"] for v in data["vectorized_loops"]}
        self.assertTrue({"dot_rev", "dot", "vscale", "vaxpy", "vclamp"}.issubset(patterns))

    def test_q31_policy_high_sqnr(self) -> None:
        data = self._run_pipeline("q31", min_sqnr=90.0)
        ver = data["verification"]
        self.assertTrue(ver["passed"])
        self.assertTrue(ver["simd_bit_exact"])
        self.assertEqual(ver["overflow_count"], 0)
        self.assertGreaterEqual(ver["sqnr_db"], 90.0)

    def test_q15_policy_and_manual_overrides(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cfg = os.path.join(tmp, "cfg.json")
            with open(cfg, "w", encoding="utf-8") as f:
                json.dump(
                    {
                        "overrides": {
                            "BiquadState::z1": "Q4.28",
                            "BiquadState::z2": "Q4.28",
                        }
                    },
                    f,
                )
            data = self._run_pipeline("q15", min_sqnr=55.0, config_path=cfg)
            self.assertEqual(data["quant_plan"]["symbols"]["BiquadState::z1"], "Q4.28")
            self.assertEqual(data["quant_plan"]["symbols"]["BiquadState::z2"], "Q4.28")
            self.assertTrue(data["verification"]["passed"])
            self.assertTrue(data["verification"]["simd_bit_exact"])


if __name__ == "__main__":
    unittest.main()
