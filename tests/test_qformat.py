from __future__ import annotations

import unittest

from ff_cvter.ir.types import CType, QFormat


class TestQFormat(unittest.TestCase):
    def test_q15_boundary_one(self) -> None:
        # 1.0 overflows Q1.15 (max_float = 32767/32768 < 1.0), so from_peak(1.0, 16) must leave headroom
        q = QFormat.from_peak(1.0, bits=16, headroom_bits=1, safety_margin=1.25)
        self.assertLessEqual(q.frac, 13)
        self.assertGreaterEqual(q.max_float, 1.25)

    def test_q31_bounds_and_quantize(self) -> None:
        q = QFormat(bits=32, frac=28)
        self.assertEqual(q.c_type, "int32_t")
        self.assertEqual(q.quantize(0.5), 1 << 27)
        self.assertEqual(q.quantize(-0.5), -(1 << 27))
        self.assertAlmostEqual(q.dequantize(q.quantize(0.123456)), 0.123456, places=6)

    def test_saturation_on_quantize(self) -> None:
        q = QFormat(bits=16, frac=15)
        self.assertEqual(q.quantize(1.5), 32767)
        self.assertEqual(q.quantize(-1.5), -32768)

    def test_parse_variants(self) -> None:
        self.assertEqual(QFormat.parse("Q15"), QFormat(bits=16, frac=15))
        self.assertEqual(QFormat.parse("Q1.15"), QFormat(bits=16, frac=15))
        self.assertEqual(QFormat.parse("Q4.28"), QFormat(bits=32, frac=28))
        self.assertEqual(QFormat.parse("Q31"), QFormat(bits=32, frac=31))

    def test_ctype_helpers(self) -> None:
        t = CType(base="float", ptr_depth=1, is_const=True)
        self.assertTrue(t.is_float_ptr)
        self.assertFalse(t.is_float_scalar)
        self.assertEqual(t.c_spelling("buf"), "const float *buf")


if __name__ == "__main__":
    unittest.main()
