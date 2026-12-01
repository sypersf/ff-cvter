from __future__ import annotations

import os
import platform
import subprocess
import tempfile
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.realpath(__file__)))
RUNTIME_DIR = os.path.join(ROOT, "ff_cvter", "runtime")


_C_TEST_SRC = r"""
#define FF_TRACK_OVERFLOW 1
#define FF_OVERFLOW_STORAGE 1
#include "ff_fixed.h"
#include "ff_math.h"
#include "ff_simd_scalar.h"
#if defined(__ARM_NEON) || defined(__aarch64__)
#include "ff_simd_neon.h"
#endif

#include <assert.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>

static uint32_t rng_state = 0x12345678u;
static uint32_t xorshift32(void) {
    uint32_t x = rng_state;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    rng_state = x;
    return x;
}

static void test_fixed_edge_cases(void) {
    /* -32768 * -32768 in Q15 -> +1.0 -> saturates to 32767 */
    g_ff_overflow_count = 0;
    int16_t p = ff_mul_q16(-32768, 15, -32768, 15, 15);
    assert(p == INT16_MAX);
    assert(g_ff_overflow_count == 1);

    /* INT32_MIN negation saturates cleanly */
    assert(ff_neg_q32(INT32_MIN) == INT32_MAX);
    assert(ff_fabs_q32(INT32_MIN, 16, 15) == INT32_MAX / 2 + 1 || ff_fabs_q32(INT32_MIN, 16, 15) >= (1LL << 30));

    /* Rounding half-up */
    assert(ff_rshift_round64(3, 1) == 2);
    assert(ff_rshift_round64(-1, 1) == 0);
    assert(ff_rshift_round64(-3, 1) == -1);
}

static void test_math_accuracy(void) {
    /* sqrt in Q24 */
    double xs[] = {0.01, 0.25, 0.5, 1.0, 2.0, 9.5, 50.0};
    for (int i = 0; i < 7; i++) {
        int32_t fx = ff_from_float_q32(xs[i], 24);
        int32_t fr = ff_sqrt_q32(fx, 24, 24);
        double got = ff_to_float(fr, 24);
        double ref = sqrt(xs[i]);
        assert(fabs(got - ref) < 1e-6);
    }

    /* log2, log, log10 in Q24 (< 1e-6 vs exact quantized input xq) */
    double lxs[] = {0.001, 0.1, 0.5, 1.0, 1.5, 3.7, 16.0};
    for (int i = 0; i < 7; i++) {
        int32_t fx = ff_from_float_q32(lxs[i], 24);
        double xq = ff_to_float(fx, 24);
        assert(fabs(ff_to_float(ff_log2_q32(fx, 24, 24), 24) - log2(xq)) < 1e-6);
        assert(fabs(ff_to_float(ff_log_q32(fx, 24, 24), 24) - log(xq)) < 1e-6);
        assert(fabs(ff_to_float(ff_log10_q32(fx, 24, 24), 24) - log10(xq)) < 1e-6);
    }

    /* exp2, exp, pow, sin, cos, tanh (< 1e-6 for sin, cos, exp2) */
    for (int i = -6; i <= 6; i++) {
        double v = i * 0.4;
        int32_t fx = ff_from_float_q32(v, 24);
        assert(fabs(ff_to_float(ff_exp2_q32(fx, 24, 24), 24) - exp2(v)) < 1e-6);
        assert(fabs(ff_to_float(ff_exp_q32(fx, 24, 20), 20) - exp(v)) < 2e-3);
        assert(fabs(ff_to_float(ff_sin_q32(fx, 24, 24), 24) - sin(v)) < 1e-6);
        assert(fabs(ff_to_float(ff_cos_q32(fx, 24, 24), 24) - cos(v)) < 1e-6);
        assert(fabs(ff_to_float(ff_tanh_q32(fx, 24, 24), 24) - tanh(v)) < 1e-4);
    }
    int32_t base = ff_from_float_q32(2.5, 24);
    int32_t ex = ff_from_float_q32(1.75, 24);
    assert(fabs(ff_to_float(ff_pow_q32(base, 24, ex, 24, 20), 20) - pow(2.5, 1.75)) < 1e-3);

    /* asin, acos, atan, atan2, floor, ceil */
    double axs[] = {-0.99, -0.75, -0.5, -0.1, 0.0, 0.1, 0.5, 0.75, 0.99, 1.0};
    for (int i = 0; i < 10; i++) {
        int32_t fx = ff_from_float_q32(axs[i], 24);
        assert(fabs(ff_to_float(ff_asin_q32(fx, 24, 24), 24) - asin(axs[i])) < 1e-4);
        assert(fabs(ff_to_float(ff_acos_q32(fx, 24, 24), 24) - acos(axs[i])) < 1e-4);
        assert(fabs(ff_to_float(ff_atan_q32(fx, 24, 24), 24) - atan(axs[i])) < 1e-4);
    }
    assert(fabs(ff_to_float(ff_atan2_q32(ff_from_float_q32(-2.0, 24), 24, ff_from_float_q32(-3.0, 24), 24, 24), 24) - atan2(-2.0, -3.0)) < 1e-4);
    assert(ff_to_float(ff_floor_q32(ff_from_float_q32(-1.25, 24), 24, 24), 24) == -2.0);
    assert(ff_to_float(ff_ceil_q32(ff_from_float_q32(-1.25, 24), 24, 24), 24) == -1.0);
    double txs[] = {-1.2, -0.7, -0.25, 0.0, 0.25, 0.7, 1.2};
    for (int i = 0; i < 7; i++) {
        int32_t fx = ff_from_float_q32(txs[i], 24);
        double xq = ff_to_float(fx, 24);
        assert(fabs(ff_to_float(ff_tan_q32(fx, 24, 24), 24) - tan(xq)) < 1e-5);
    }
}

#if defined(__ARM_NEON) || defined(__aarch64__)
static void test_neon_bit_exact(void) {
    /* Non-multiple-of-8 tail lengths + corner values */
    int lengths[] = {1, 3, 7, 8, 9, 15, 67, 131};
    for (int li = 0; li < 8; li++) {
        int n = lengths[li];
        int16_t a16[200], b16[200], out16_s[200], out16_n[200];
        int32_t a32[200], b32[200], out32_s[200], out32_n[200];

        for (int i = 0; i < n; i++) {
            a16[i] = (int16_t)(xorshift32() & 0xFFFF);
            b16[i] = (int16_t)(xorshift32() & 0xFFFF);
            a32[i] = (int32_t)xorshift32() >> 4;
            b32[i] = (int32_t)xorshift32() >> 4;
            out16_s[i] = out16_n[i] = (int16_t)(xorshift32() & 0xFFFF);
            out32_s[i] = out32_n[i] = (int32_t)xorshift32() >> 4;
        }
        /* Inject extreme corner values */
        a16[0] = INT16_MIN; b16[0] = INT16_MIN;
        if (n > 1) { a16[n - 1] = INT16_MAX; b16[n - 1] = INT16_MIN; }

        assert(ff_simd_dot_q16_scalar(a16, b16, n) == ff_simd_dot_q16_neon(a16, b16, n));
        assert(ff_simd_dot_q32_scalar(a32, b32, n) == ff_simd_dot_q32_neon(a32, b32, n));
        assert(ff_simd_dot_scaled_q32_scalar(a32, b32, n, 12) == ff_simd_dot_scaled_q32_neon(a32, b32, n, 12));
        assert(ff_simd_dot_rev_q16_scalar(a16 + n - 1, b16, n) == ff_simd_dot_rev_q16_neon(a16 + n - 1, b16, n));
        assert(ff_simd_dot_rev_q32_scalar(a32 + n - 1, b32, n) == ff_simd_dot_rev_q32_neon(a32 + n - 1, b32, n));
        assert(ff_simd_dot_rev_scaled_q32_scalar(a32 + n - 1, b32, n, 12) == ff_simd_dot_rev_scaled_q32_neon(a32 + n - 1, b32, n, 12));

        ff_simd_vscale_q16_scalar(out16_s, a16, 19876, 15, n);
        ff_simd_vscale_q16_neon(out16_n, a16, 19876, 15, n);
        for (int i = 0; i < n; i++) assert(out16_s[i] == out16_n[i]);

        ff_simd_vscale_q32_scalar(out32_s, a32, 123456789, 26, n);
        ff_simd_vscale_q32_neon(out32_n, a32, 123456789, 26, n);
        for (int i = 0; i < n; i++) assert(out32_s[i] == out32_n[i]);

        ff_simd_vadd_q16_scalar(out16_s, a16, b16, 14, 14, 14, n);
        ff_simd_vadd_q16_neon(out16_n, a16, b16, 14, 14, 14, n);
        for (int i = 0; i < n; i++) assert(out16_s[i] == out16_n[i]);

        ff_simd_vsub_q32_scalar(out32_s, a32, b32, 24, 24, 24, n);
        ff_simd_vsub_q32_neon(out32_n, a32, b32, 24, 24, 24, n);
        for (int i = 0; i < n; i++) assert(out32_s[i] == out32_n[i]);

        ff_simd_vmul_q16_scalar(out16_s, a16, b16, 15, n);
        ff_simd_vmul_q16_neon(out16_n, a16, b16, 15, n);
        for (int i = 0; i < n; i++) assert(out16_s[i] == out16_n[i]);

        ff_simd_vmul_q32_scalar(out32_s, a32, b32, 24, n);
        ff_simd_vmul_q32_neon(out32_n, a32, b32, 24, n);
        for (int i = 0; i < n; i++) assert(out32_s[i] == out32_n[i]);

        for (int i = 0; i < n; i++) out16_s[i] = out16_n[i] = a16[i];
        ff_simd_vaxpy_q16_scalar(out16_s, b16, 11000, 14, n);
        ff_simd_vaxpy_q16_neon(out16_n, b16, 11000, 14, n);
        for (int i = 0; i < n; i++) assert(out16_s[i] == out16_n[i]);

        for (int i = 0; i < n; i++) out32_s[i] = out32_n[i] = a32[i];
        ff_simd_vaxpy_q32_scalar(out32_s, b32, 200000000, 26, n);
        ff_simd_vaxpy_q32_neon(out32_n, b32, 200000000, 26, n);
        for (int i = 0; i < n; i++) assert(out32_s[i] == out32_n[i]);

        ff_simd_vclamp_q16_scalar(out16_s, a16, -12000, 12000, n);
        ff_simd_vclamp_q16_neon(out16_n, a16, -12000, 12000, n);
        for (int i = 0; i < n; i++) assert(out16_s[i] == out16_n[i]);

        ff_simd_vclamp_q32_scalar(out32_s, a32, -50000000, 50000000, n);
        ff_simd_vclamp_q32_neon(out32_n, a32, -50000000, 50000000, n);
        for (int i = 0; i < n; i++) assert(out32_s[i] == out32_n[i]);

        /* Radix-2 butterfly bit-exact test (32-bit and 16-bit twiddles) */
        int32_t br1_s[200], bi1_s[200], br2_s[200], bi2_s[200];
        int32_t br1_n[200], bi1_n[200], br2_n[200], bi2_n[200];
        int32_t twr32[200], twi32[200];
        int16_t twr16[200], twi16[200];
        for (int i = 0; i < n; i++) {
            br1_s[i] = br1_n[i] = a32[i] >> 2;
            bi1_s[i] = bi1_n[i] = b32[i] >> 2;
            br2_s[i] = br2_n[i] = out32_s[i] >> 2;
            bi2_s[i] = bi2_n[i] = (a32[i] - b32[i]) >> 3;
            twr32[i] = (int32_t)(cos((double)i * 0.1) * (double)(1 << 29));
            twi32[i] = (int32_t)(-sin((double)i * 0.1) * (double)(1 << 29));
            twr16[i] = (int16_t)(cos((double)i * 0.1) * (double)(1 << 14));
            twi16[i] = (int16_t)(-sin((double)i * 0.1) * (double)(1 << 14));
        }
        ff_simd_butterfly_q32_scalar(br1_s, bi1_s, br2_s, bi2_s, twr32, twi32, 29, n);
        ff_simd_butterfly_q32_neon(br1_n, bi1_n, br2_n, bi2_n, twr32, twi32, 29, n);
        for (int i = 0; i < n; i++) {
            assert(br1_s[i] == br1_n[i] && bi1_s[i] == bi1_n[i]);
            assert(br2_s[i] == br2_n[i] && bi2_s[i] == bi2_n[i]);
        }
        ff_simd_butterfly_q32_tw16_scalar(br1_s, bi1_s, br2_s, bi2_s, twr16, twi16, 14, n);
        ff_simd_butterfly_q32_tw16_neon(br1_n, bi1_n, br2_n, bi2_n, twr16, twi16, 14, n);
        for (int i = 0; i < n; i++) {
            assert(br1_s[i] == br1_n[i] && bi1_s[i] == bi1_n[i]);
            assert(br2_s[i] == br2_n[i] && bi2_s[i] == bi2_n[i]);
        }
    }
}
#endif

int main(void) {
    test_fixed_edge_cases();
    test_math_accuracy();
#if defined(__ARM_NEON) || defined(__aarch64__)
    test_neon_bit_exact();
#endif
    printf("RUNTIME_SIMD_TESTS_OK\n");
    return 0;
}
"""


class TestRuntimeAndSimd(unittest.TestCase):
    def test_runtime_math_and_neon_bit_exact(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            src = os.path.join(tmp, "test_rt.c")
            exe = os.path.join(tmp, "test_rt")
            with open(src, "w", encoding="utf-8") as f:
                f.write(_C_TEST_SRC)
            comp = subprocess.run(
                ["clang", "-O2", "-std=c11", "-Wall", "-Wextra", "-Werror", "-I", RUNTIME_DIR, src, "-lm", "-o", exe],
                capture_output=True,
                text=True,
            )
            self.assertEqual(comp.returncode, 0, msg=comp.stderr)
            run = subprocess.run([exe], capture_output=True, text=True)
            self.assertEqual(run.returncode, 0, msg=run.stderr + run.stdout)
            self.assertIn("RUNTIME_SIMD_TESTS_OK", run.stdout)

    def test_avx2_cross_compile_all_kernels(self) -> None:
        arch = platform.machine().lower()
        target = "x86_64-apple-darwin" if platform.system().lower() == "darwin" else "x86_64-linux-gnu"
        flags = ["-mavx2", "-DFF_BACKEND_AVX2", "-Wall", "-Wextra", "-Werror"]
        if arch not in ("x86_64", "amd64"):
            flags.insert(0, f"--target={target}")
        code = (
            '#include "ff_simd.h"\n'
            "int64_t use_all(const int16_t *a16, const int16_t *b16, int16_t *o16,"
            " const int32_t *a32, const int32_t *b32, int32_t *o32, int n) {\n"
            "  int64_t acc = ff_simd_dot_q16(a16, b16, n) + ff_simd_dot_q32(a32, b32, n);\n"
            "  acc += ff_simd_dot_scaled_q32(a32, b32, n, 12) + ff_simd_dot_rev_scaled_q32(a32, b32, n, 12);\n"
            "  acc += ff_simd_dot_rev_q16(a16, b16, n) + ff_simd_dot_rev_q32(a32, b32, n);\n"
            "  ff_simd_vscale_q16(o16, a16, 16384, 15, n); ff_simd_vscale_q32(o32, a32, 1<<28, 29, n);\n"
            "  ff_simd_vadd_q16(o16, a16, b16, 14, 14, 14, n); ff_simd_vadd_q32(o32, a32, b32, 24, 24, 24, n);\n"
            "  ff_simd_vsub_q16(o16, a16, b16, 14, 14, 14, n); ff_simd_vsub_q32(o32, a32, b32, 24, 24, 24, n);\n"
            "  ff_simd_vmul_q16(o16, a16, b16, 15, n); ff_simd_vmul_q32(o32, a32, b32, 24, n);\n"
            "  ff_simd_vaxpy_q16(o16, a16, 16384, 15, n); ff_simd_vaxpy_q32(o32, a32, 1<<28, 29, n);\n"
            "  ff_simd_vclamp_q16(o16, a16, -100, 100, n); ff_simd_vclamp_q32(o32, a32, -100, 100, n);\n"
            "  ff_simd_butterfly_q32(o32, (int32_t*)a32, (int32_t*)b32, o32, a32, b32, 29, n);\n"
            "  ff_simd_butterfly_q32_tw16(o32, (int32_t*)a32, (int32_t*)b32, o32, a16, b16, 14, n);\n"
            "  return acc;\n"
            "}\n"
        )
        comp = subprocess.run(
            ["clang", "-x", "c", "-O2", "-std=c11", "-I", RUNTIME_DIR, *flags, "-fsyntax-only", "-"],
            input=code,
            capture_output=True,
            text=True,
        )
        self.assertEqual(comp.returncode, 0, msg=comp.stderr)

    def test_propagate_inf_sentinel(self) -> None:
        code = r"""
#define FF_TRACK_OVERFLOW 1
#define FF_OVERFLOW_STORAGE 1
#define FF_PROPAGATE_INF 1
#include "ff_fixed.h"
#include "ff_math.h"
#include <assert.h>
#include <stdio.h>

int main(void) {
    g_ff_overflow_count = 0;
    int32_t inf_val = ff_div_q32(1LL << 29, 29, 0, 30, 25);
    assert(g_ff_overflow_count == 1);
    assert(inf_val == INT32_MAX);
    int32_t lg = ff_log10_q32(inf_val, 25, 29);
    int32_t db = ff_mul_q32(20LL << 25, 25, lg, 29, 24);
    assert(ff_isinf_q32(db) == 1);
    assert(ff_isinf_q32(16777216) == 0);
    assert(g_ff_overflow_count == 1);
    printf("PROPAGATE_INF_OK\n");
    return 0;
}
"""
        with tempfile.TemporaryDirectory() as tmp:
            src = os.path.join(tmp, "test_inf.c")
            exe = os.path.join(tmp, "test_inf")
            with open(src, "w", encoding="utf-8") as f:
                f.write(code)
            comp = subprocess.run(
                ["clang", "-O2", "-std=c11", "-Wall", "-Wextra", "-Werror", "-I", RUNTIME_DIR, src, "-o", exe],
                capture_output=True,
                text=True,
            )
            self.assertEqual(comp.returncode, 0, msg=comp.stderr)
            run = subprocess.run([exe], capture_output=True, text=True)
            self.assertEqual(run.returncode, 0, msg=run.stderr + run.stdout)
            self.assertIn("PROPAGATE_INF_OK", run.stdout)


if __name__ == "__main__":
    unittest.main()
