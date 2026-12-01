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
IMU_DIR = os.path.join(ROOT, "examples", "imu_control")
SRCS = [
    os.path.join(IMU_DIR, "ahrs_madgwick.c"),
    os.path.join(IMU_DIR, "kalman_pid.c"),
]
DRIVER = os.path.join(IMU_DIR, "driver.c")


class TestImuControlDouble(unittest.TestCase):
    def _run_imu(self, policy: str, min_sqnr: float) -> dict:
        with tempfile.TemporaryDirectory() as out_dir:
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = cli_main(
                    [
                        "run",
                        *SRCS,
                        "-I",
                        IMU_DIR,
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

            for fname in ("ahrs_madgwick.c", "ahrs_madgwick.h", "kalman_pid.c", "kalman_pid.h"):
                with open(os.path.join(out_dir, fname), "r", encoding="utf-8") as f:
                    code = f.read()
                self.assertIsNone(
                    re.search(r"\b(float|double|sqrt|atan2|asin|fabs|fmax|fmin)\b", code),
                    msg=f"Unexpected floating-point token in {fname}:\n{code}",
                )
            return data

    def test_imu_control_double_q31(self) -> None:
        data = self._run_imu("q31", min_sqnr=75.0)
        v = data["verification"]
        self.assertTrue(v["passed"])
        self.assertTrue(v["simd_bit_exact"])
        self.assertEqual(v["overflow_count"], 0)
        self.assertTrue(v["neon_compile_ok"])
        self.assertTrue(v["avx2_compile_ok"])

    def test_imu_control_double_audio_mixed(self) -> None:
        data = self._run_imu("audio-mixed", min_sqnr=60.0)
        v = data["verification"]
        self.assertTrue(v["passed"])
        self.assertTrue(v["simd_bit_exact"])
        self.assertEqual(v["overflow_count"], 0)
        self.assertTrue(v["neon_compile_ok"])
        self.assertTrue(v["avx2_compile_ok"])


if __name__ == "__main__":
    unittest.main()
