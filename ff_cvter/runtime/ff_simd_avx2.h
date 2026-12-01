#ifndef FF_SIMD_AVX2_H
#define FF_SIMD_AVX2_H

#include <immintrin.h>
#include "ff_simd_scalar.h"

#ifdef __cplusplus
extern "C" {
#endif

/* 3-instruction arithmetic shift right for 4x int64_t in AVX2 (0 < shift < 64) */
FF_INLINE __m256i ff_avx2_srai_epi64(__m256i x, int shift) {
    __m256i sign = _mm256_cmpgt_epi64(_mm256_setzero_si256(), x);
    __m256i logical = _mm256_srli_epi64(x, shift);
    __m256i fill = _mm256_slli_epi64(sign, 64 - shift);
    return _mm256_or_si256(logical, fill);
}

FF_INLINE __m256i ff_avx2_rshift_round_epi64(__m256i x, int shift) {
    __m256i half = _mm256_set1_epi64x((int64_t)1 << (shift - 1));
    return ff_avx2_srai_epi64(_mm256_add_epi64(x, half), shift);
}

FF_INLINE int64_t ff_avx2_hsum_epi64(__m256i v) {
    int64_t buf[4];
    _mm256_storeu_si256((__m256i *)buf, v);
    return buf[0] + buf[1] + buf[2] + buf[3];
}

/* Saturate 4x int64_t (shifted into int32 range) to 4x int32_t */
FF_INLINE __m128i ff_avx2_sat32_from_epi64(__m256i v) {
    /* Clamp each 64-bit lane to [INT32_MIN, INT32_MAX] using cmpgt_epi64 + blendv */
    __m256i vmax = _mm256_set1_epi64x(INT32_MAX);
    __m256i vmin = _mm256_set1_epi64x(INT32_MIN);
    __m256i over = _mm256_cmpgt_epi64(v, vmax);
    __m256i under = _mm256_cmpgt_epi64(vmin, v);
    v = _mm256_blendv_epi8(v, vmax, over);
    v = _mm256_blendv_epi8(v, vmin, under);
    /* Gather low 32 bits of each 64-bit lane: [0, 2, 4, 6] */
    __m256i perm = _mm256_permutevar8x32_epi32(v, _mm256_setr_epi32(0, 2, 4, 6, 0, 2, 4, 6));
    return _mm256_castsi256_si128(perm);
}

FF_INLINE int64_t ff_simd_dot_q16_avx2(const int16_t *a, const int16_t *b, int n) {
    int i = 0;
    __m256i acc_even = _mm256_setzero_si256();
    __m256i acc_odd = _mm256_setzero_si256();
    for (; i + 8 <= n; i += 8) {
        /* Widen 8x int16 -> 8x int32 so -32768*-32768 never overflows int32 */
        __m256i va = _mm256_cvtepi16_epi32(_mm_loadu_si128((const __m128i *)(a + i)));
        __m256i vb = _mm256_cvtepi16_epi32(_mm_loadu_si128((const __m128i *)(b + i)));
        acc_even = _mm256_add_epi64(acc_even, _mm256_mul_epi32(va, vb));
        __m256i va_odd = _mm256_srli_epi64(va, 32);
        __m256i vb_odd = _mm256_srli_epi64(vb, 32);
        acc_odd = _mm256_add_epi64(acc_odd, _mm256_mul_epi32(va_odd, vb_odd));
    }
    int64_t acc = ff_avx2_hsum_epi64(_mm256_add_epi64(acc_even, acc_odd));
    for (; i < n; i++) {
        acc += (int64_t)a[i] * (int64_t)b[i];
    }
    return acc;
}

FF_INLINE int64_t ff_simd_dot_q32_avx2(const int32_t *a, const int32_t *b, int n) {
    int i = 0;
    __m256i acc_even = _mm256_setzero_si256();
    __m256i acc_odd = _mm256_setzero_si256();
    for (; i + 8 <= n; i += 8) {
        __m256i va = _mm256_loadu_si256((const __m256i *)(a + i));
        __m256i vb = _mm256_loadu_si256((const __m256i *)(b + i));
        acc_even = _mm256_add_epi64(acc_even, _mm256_mul_epi32(va, vb));
        __m256i va_odd = _mm256_srli_epi64(va, 32);
        __m256i vb_odd = _mm256_srli_epi64(vb, 32);
        acc_odd = _mm256_add_epi64(acc_odd, _mm256_mul_epi32(va_odd, vb_odd));
    }
    int64_t acc = ff_avx2_hsum_epi64(_mm256_add_epi64(acc_even, acc_odd));
    for (; i < n; i++) {
        acc += (int64_t)a[i] * (int64_t)b[i];
    }
    return acc;
}

FF_INLINE int64_t ff_simd_dot_rev_q16_avx2(const int16_t *a, const int16_t *b, int n) {
    int i = 0;
    __m256i acc_even = _mm256_setzero_si256();
    __m256i acc_odd = _mm256_setzero_si256();
    __m256i rev_idx = _mm256_setr_epi32(7, 6, 5, 4, 3, 2, 1, 0);
    for (; i + 8 <= n; i += 8) {
        __m256i raw = _mm256_cvtepi16_epi32(_mm_loadu_si128((const __m128i *)(a - i - 7)));
        __m256i va = _mm256_permutevar8x32_epi32(raw, rev_idx);
        __m256i vb = _mm256_cvtepi16_epi32(_mm_loadu_si128((const __m128i *)(b + i)));
        acc_even = _mm256_add_epi64(acc_even, _mm256_mul_epi32(va, vb));
        acc_odd = _mm256_add_epi64(
            acc_odd, _mm256_mul_epi32(_mm256_srli_epi64(va, 32), _mm256_srli_epi64(vb, 32))
        );
    }
    int64_t acc = ff_avx2_hsum_epi64(_mm256_add_epi64(acc_even, acc_odd));
    for (; i < n; i++) {
        acc += (int64_t)a[-i] * (int64_t)b[i];
    }
    return acc;
}

FF_INLINE int64_t ff_simd_dot_rev_q32_avx2(const int32_t *a, const int32_t *b, int n) {
    int i = 0;
    __m256i acc_even = _mm256_setzero_si256();
    __m256i acc_odd = _mm256_setzero_si256();
    __m256i rev_idx = _mm256_setr_epi32(7, 6, 5, 4, 3, 2, 1, 0);
    for (; i + 8 <= n; i += 8) {
        __m256i raw = _mm256_loadu_si256((const __m256i *)(a - i - 7));
        __m256i va = _mm256_permutevar8x32_epi32(raw, rev_idx);
        __m256i vb = _mm256_loadu_si256((const __m256i *)(b + i));
        acc_even = _mm256_add_epi64(acc_even, _mm256_mul_epi32(va, vb));
        acc_odd = _mm256_add_epi64(
            acc_odd, _mm256_mul_epi32(_mm256_srli_epi64(va, 32), _mm256_srli_epi64(vb, 32))
        );
    }
    int64_t acc = ff_avx2_hsum_epi64(_mm256_add_epi64(acc_even, acc_odd));
    for (; i < n; i++) {
        acc += (int64_t)a[-i] * (int64_t)b[i];
    }
    return acc;
}

FF_INLINE int64_t ff_simd_dot_scaled_q32_avx2(const int32_t *a, const int32_t *b, int n, int rshift) {
    if (rshift <= 0 || rshift >= 63) {
        return ff_simd_dot_scaled_q32_scalar(a, b, n, rshift);
    }
    int i = 0;
    __m256i acc_even = _mm256_setzero_si256();
    __m256i acc_odd = _mm256_setzero_si256();
    for (; i + 8 <= n; i += 8) {
        __m256i va = _mm256_loadu_si256((const __m256i *)(a + i));
        __m256i vb = _mm256_loadu_si256((const __m256i *)(b + i));
        __m256i pe = ff_avx2_rshift_round_epi64(_mm256_mul_epi32(va, vb), rshift);
        __m256i po = ff_avx2_rshift_round_epi64(
            _mm256_mul_epi32(_mm256_srli_epi64(va, 32), _mm256_srli_epi64(vb, 32)), rshift
        );
        acc_even = _mm256_add_epi64(acc_even, pe);
        acc_odd = _mm256_add_epi64(acc_odd, po);
    }
    int64_t acc = ff_avx2_hsum_epi64(_mm256_add_epi64(acc_even, acc_odd));
    for (; i < n; i++) {
        acc += ff_rshift_round64((int64_t)a[i] * (int64_t)b[i], rshift);
    }
    return acc;
}

FF_INLINE int64_t ff_simd_dot_rev_scaled_q32_avx2(const int32_t *a, const int32_t *b, int n, int rshift) {
    if (rshift <= 0 || rshift >= 63) {
        return ff_simd_dot_rev_scaled_q32_scalar(a, b, n, rshift);
    }
    int i = 0;
    __m256i acc_even = _mm256_setzero_si256();
    __m256i acc_odd = _mm256_setzero_si256();
    __m256i rev_idx = _mm256_setr_epi32(7, 6, 5, 4, 3, 2, 1, 0);
    for (; i + 8 <= n; i += 8) {
        __m256i raw = _mm256_loadu_si256((const __m256i *)(a - i - 7));
        __m256i va = _mm256_permutevar8x32_epi32(raw, rev_idx);
        __m256i vb = _mm256_loadu_si256((const __m256i *)(b + i));
        __m256i pe = ff_avx2_rshift_round_epi64(_mm256_mul_epi32(va, vb), rshift);
        __m256i po = ff_avx2_rshift_round_epi64(
            _mm256_mul_epi32(_mm256_srli_epi64(va, 32), _mm256_srli_epi64(vb, 32)), rshift
        );
        acc_even = _mm256_add_epi64(acc_even, pe);
        acc_odd = _mm256_add_epi64(acc_odd, po);
    }
    int64_t acc = ff_avx2_hsum_epi64(_mm256_add_epi64(acc_even, acc_odd));
    for (; i < n; i++) {
        acc += ff_rshift_round64((int64_t)a[-i] * (int64_t)b[i], rshift);
    }
    return acc;
}

FF_INLINE void ff_simd_vscale_q16_avx2(int16_t *out, const int16_t *in, int16_t gain, int shift, int n) {
#ifdef FF_TRACK_OVERFLOW
    ff_simd_vscale_q16_scalar(out, in, gain, shift, n);
    return;
#else
    if (shift <= 0 || shift >= 31) {
        ff_simd_vscale_q16_scalar(out, in, gain, shift, n);
        return;
    }
    int i = 0;
    __m256i vgain = _mm256_set1_epi32((int32_t)gain);
    __m256i vhalf = _mm256_set1_epi32((int32_t)1 << (shift - 1));
    for (; i + 8 <= n; i += 8) {
        __m256i vin = _mm256_cvtepi16_epi32(_mm_loadu_si128((const __m128i *)(in + i)));
        __m256i prod = _mm256_mullo_epi32(vin, vgain);
        __m256i shifted = _mm256_srai_epi32(_mm256_add_epi32(prod, vhalf), shift);
        __m256i packed = _mm256_packs_epi32(shifted, shifted);
        packed = _mm256_permute4x64_epi64(packed, 0xD8);
        _mm_storeu_si128((__m128i *)(out + i), _mm256_castsi256_si128(packed));
    }
    for (; i < n; i++) {
        int64_t prod = (int64_t)in[i] * (int64_t)gain;
        out[i] = ff_sat16(ff_rshift_round64(prod, shift));
    }
#endif
}

FF_INLINE void ff_simd_vscale_q32_avx2(int32_t *out, const int32_t *in, int32_t gain, int shift, int n) {
#ifdef FF_TRACK_OVERFLOW
    ff_simd_vscale_q32_scalar(out, in, gain, shift, n);
    return;
#else
    if (shift <= 0 || shift >= 63) {
        ff_simd_vscale_q32_scalar(out, in, gain, shift, n);
        return;
    }
    int i = 0;
    __m256i vgain = _mm256_set1_epi64x((int64_t)gain);
    for (; i + 4 <= n; i += 4) {
        __m256i vin = _mm256_cvtepi32_epi64(_mm_loadu_si128((const __m128i *)(in + i)));
        __m256i prod = _mm256_mul_epi32(vin, vgain);
        __m256i shifted = ff_avx2_rshift_round_epi64(prod, shift);
        _mm_storeu_si128((__m128i *)(out + i), ff_avx2_sat32_from_epi64(shifted));
    }
    for (; i < n; i++) {
        int64_t prod = (int64_t)in[i] * (int64_t)gain;
        out[i] = ff_sat32(ff_rshift_round64(prod, shift));
    }
#endif
}

FF_INLINE void ff_simd_vadd_q16_avx2(
    int16_t *out, const int16_t *a, const int16_t *b, int fa, int fb, int fout, int n
) {
#ifdef FF_TRACK_OVERFLOW
    ff_simd_vadd_q16_scalar(out, a, b, fa, fb, fout, n);
    return;
#else
    if (fa == fb && fb == fout) {
        int i = 0;
        for (; i + 16 <= n; i += 16) {
            __m256i va = _mm256_loadu_si256((const __m256i *)(a + i));
            __m256i vb = _mm256_loadu_si256((const __m256i *)(b + i));
            _mm256_storeu_si256((__m256i *)(out + i), _mm256_adds_epi16(va, vb));
        }
        for (; i < n; i++) {
            out[i] = ff_sat16((int64_t)a[i] + (int64_t)b[i]);
        }
    } else {
        ff_simd_vadd_q16_scalar(out, a, b, fa, fb, fout, n);
    }
#endif
}

FF_INLINE void ff_simd_vadd_q32_avx2(
    int32_t *out, const int32_t *a, const int32_t *b, int fa, int fb, int fout, int n
) {
#ifdef FF_TRACK_OVERFLOW
    ff_simd_vadd_q32_scalar(out, a, b, fa, fb, fout, n);
    return;
#else
    if (fa == fb && fb == fout) {
        int i = 0;
        for (; i + 4 <= n; i += 4) {
            __m256i va = _mm256_cvtepi32_epi64(_mm_loadu_si128((const __m128i *)(a + i)));
            __m256i vb = _mm256_cvtepi32_epi64(_mm_loadu_si128((const __m128i *)(b + i)));
            _mm_storeu_si128((__m128i *)(out + i), ff_avx2_sat32_from_epi64(_mm256_add_epi64(va, vb)));
        }
        for (; i < n; i++) {
            out[i] = ff_sat32((int64_t)a[i] + (int64_t)b[i]);
        }
    } else {
        ff_simd_vadd_q32_scalar(out, a, b, fa, fb, fout, n);
    }
#endif
}

FF_INLINE void ff_simd_vsub_q16_avx2(
    int16_t *out, const int16_t *a, const int16_t *b, int fa, int fb, int fout, int n
) {
#ifdef FF_TRACK_OVERFLOW
    ff_simd_vsub_q16_scalar(out, a, b, fa, fb, fout, n);
    return;
#else
    if (fa == fb && fb == fout) {
        int i = 0;
        for (; i + 16 <= n; i += 16) {
            __m256i va = _mm256_loadu_si256((const __m256i *)(a + i));
            __m256i vb = _mm256_loadu_si256((const __m256i *)(b + i));
            _mm256_storeu_si256((__m256i *)(out + i), _mm256_subs_epi16(va, vb));
        }
        for (; i < n; i++) {
            out[i] = ff_sat16((int64_t)a[i] - (int64_t)b[i]);
        }
    } else {
        ff_simd_vsub_q16_scalar(out, a, b, fa, fb, fout, n);
    }
#endif
}

FF_INLINE void ff_simd_vsub_q32_avx2(
    int32_t *out, const int32_t *a, const int32_t *b, int fa, int fb, int fout, int n
) {
#ifdef FF_TRACK_OVERFLOW
    ff_simd_vsub_q32_scalar(out, a, b, fa, fb, fout, n);
    return;
#else
    if (fa == fb && fb == fout) {
        int i = 0;
        for (; i + 4 <= n; i += 4) {
            __m256i va = _mm256_cvtepi32_epi64(_mm_loadu_si128((const __m128i *)(a + i)));
            __m256i vb = _mm256_cvtepi32_epi64(_mm_loadu_si128((const __m128i *)(b + i)));
            _mm_storeu_si128((__m128i *)(out + i), ff_avx2_sat32_from_epi64(_mm256_sub_epi64(va, vb)));
        }
        for (; i < n; i++) {
            out[i] = ff_sat32((int64_t)a[i] - (int64_t)b[i]);
        }
    } else {
        ff_simd_vsub_q32_scalar(out, a, b, fa, fb, fout, n);
    }
#endif
}

FF_INLINE void ff_simd_vmul_q16_avx2(int16_t *out, const int16_t *a, const int16_t *b, int shift, int n) {
#ifdef FF_TRACK_OVERFLOW
    ff_simd_vmul_q16_scalar(out, a, b, shift, n);
    return;
#else
    if (shift <= 0 || shift >= 31) {
        ff_simd_vmul_q16_scalar(out, a, b, shift, n);
        return;
    }
    int i = 0;
    __m256i vhalf = _mm256_set1_epi32((int32_t)1 << (shift - 1));
    for (; i + 8 <= n; i += 8) {
        __m256i va = _mm256_cvtepi16_epi32(_mm_loadu_si128((const __m128i *)(a + i)));
        __m256i vb = _mm256_cvtepi16_epi32(_mm_loadu_si128((const __m128i *)(b + i)));
        __m256i prod = _mm256_mullo_epi32(va, vb);
        __m256i shifted = _mm256_srai_epi32(_mm256_add_epi32(prod, vhalf), shift);
        __m256i packed = _mm256_packs_epi32(shifted, shifted);
        packed = _mm256_permute4x64_epi64(packed, 0xD8);
        _mm_storeu_si128((__m128i *)(out + i), _mm256_castsi256_si128(packed));
    }
    for (; i < n; i++) {
        int64_t prod = (int64_t)a[i] * (int64_t)b[i];
        out[i] = ff_sat16(ff_rshift_round64(prod, shift));
    }
#endif
}

FF_INLINE void ff_simd_vmul_q32_avx2(int32_t *out, const int32_t *a, const int32_t *b, int shift, int n) {
#ifdef FF_TRACK_OVERFLOW
    ff_simd_vmul_q32_scalar(out, a, b, shift, n);
    return;
#else
    if (shift <= 0 || shift >= 63) {
        ff_simd_vmul_q32_scalar(out, a, b, shift, n);
        return;
    }
    int i = 0;
    for (; i + 4 <= n; i += 4) {
        __m256i va = _mm256_cvtepi32_epi64(_mm_loadu_si128((const __m128i *)(a + i)));
        __m256i vb = _mm256_cvtepi32_epi64(_mm_loadu_si128((const __m128i *)(b + i)));
        __m256i prod = _mm256_mul_epi32(va, vb);
        __m256i shifted = ff_avx2_rshift_round_epi64(prod, shift);
        _mm_storeu_si128((__m128i *)(out + i), ff_avx2_sat32_from_epi64(shifted));
    }
    for (; i < n; i++) {
        int64_t prod = (int64_t)a[i] * (int64_t)b[i];
        out[i] = ff_sat32(ff_rshift_round64(prod, shift));
    }
#endif
}

FF_INLINE void ff_simd_vaxpy_q16_avx2(int16_t *out, const int16_t *in, int16_t gain, int shift, int n) {
#ifdef FF_TRACK_OVERFLOW
    ff_simd_vaxpy_q16_scalar(out, in, gain, shift, n);
    return;
#else
    if (shift <= 0 || shift >= 31) {
        ff_simd_vaxpy_q16_scalar(out, in, gain, shift, n);
        return;
    }
    int i = 0;
    __m256i vgain = _mm256_set1_epi32((int32_t)gain);
    __m256i vhalf = _mm256_set1_epi32((int32_t)1 << (shift - 1));
    for (; i + 8 <= n; i += 8) {
        __m256i vin = _mm256_cvtepi16_epi32(_mm_loadu_si128((const __m128i *)(in + i)));
        __m256i vout = _mm256_cvtepi16_epi32(_mm_loadu_si128((const __m128i *)(out + i)));
        __m256i prod = _mm256_mullo_epi32(vin, vgain);
        __m256i shifted = _mm256_srai_epi32(_mm256_add_epi32(prod, vhalf), shift);
        __m256i sum = _mm256_add_epi32(vout, shifted);
        __m256i packed = _mm256_packs_epi32(sum, sum);
        packed = _mm256_permute4x64_epi64(packed, 0xD8);
        _mm_storeu_si128((__m128i *)(out + i), _mm256_castsi256_si128(packed));
    }
    for (; i < n; i++) {
        int64_t prod = (int64_t)in[i] * (int64_t)gain;
        int64_t scaled = ff_rshift_round64(prod, shift);
        out[i] = ff_sat16((int64_t)out[i] + scaled);
    }
#endif
}

FF_INLINE void ff_simd_vaxpy_q32_avx2(int32_t *out, const int32_t *in, int32_t gain, int shift, int n) {
#ifdef FF_TRACK_OVERFLOW
    ff_simd_vaxpy_q32_scalar(out, in, gain, shift, n);
    return;
#else
    if (shift <= 0 || shift >= 63) {
        ff_simd_vaxpy_q32_scalar(out, in, gain, shift, n);
        return;
    }
    int i = 0;
    __m256i vgain = _mm256_set1_epi64x((int64_t)gain);
    for (; i + 4 <= n; i += 4) {
        __m256i vin = _mm256_cvtepi32_epi64(_mm_loadu_si128((const __m128i *)(in + i)));
        __m256i vout = _mm256_cvtepi32_epi64(_mm_loadu_si128((const __m128i *)(out + i)));
        __m256i prod = _mm256_mul_epi32(vin, vgain);
        __m256i shifted = ff_avx2_rshift_round_epi64(prod, shift);
        __m256i sum = _mm256_add_epi64(vout, shifted);
        _mm_storeu_si128((__m128i *)(out + i), ff_avx2_sat32_from_epi64(sum));
    }
    for (; i < n; i++) {
        int64_t prod = (int64_t)in[i] * (int64_t)gain;
        int64_t scaled = ff_rshift_round64(prod, shift);
        out[i] = ff_sat32((int64_t)out[i] + scaled);
    }
#endif
}

FF_INLINE void ff_simd_vclamp_q16_avx2(int16_t *out, const int16_t *in, int16_t lo, int16_t hi, int n) {
    int i = 0;
    __m256i vlo = _mm256_set1_epi16(lo);
    __m256i vhi = _mm256_set1_epi16(hi);
    for (; i + 16 <= n; i += 16) {
        __m256i v = _mm256_loadu_si256((const __m256i *)(in + i));
        v = _mm256_max_epi16(v, vlo);
        v = _mm256_min_epi16(v, vhi);
        _mm256_storeu_si256((__m256i *)(out + i), v);
    }
    for (; i < n; i++) {
        int16_t v = in[i];
        if (v < lo) v = lo;
        if (v > hi) v = hi;
        out[i] = v;
    }
}

FF_INLINE void ff_simd_vclamp_q32_avx2(int32_t *out, const int32_t *in, int32_t lo, int32_t hi, int n) {
    int i = 0;
    __m256i vlo = _mm256_set1_epi32(lo);
    __m256i vhi = _mm256_set1_epi32(hi);
    for (; i + 8 <= n; i += 8) {
        __m256i v = _mm256_loadu_si256((const __m256i *)(in + i));
        v = _mm256_max_epi32(v, vlo);
        v = _mm256_min_epi32(v, vhi);
        _mm256_storeu_si256((__m256i *)(out + i), v);
    }
    for (; i < n; i++) {
        int32_t v = in[i];
        if (v < lo) v = lo;
        if (v > hi) v = hi;
        out[i] = v;
    }
}

FF_INLINE void ff_simd_butterfly_q32_avx2(
    int32_t *re1, int32_t *im1, int32_t *re2, int32_t *im2,
    const int32_t *tw_re, const int32_t *tw_im, int tw_frac, int half
) {
#ifdef FF_TRACK_OVERFLOW
    ff_simd_butterfly_q32_scalar(re1, im1, re2, im2, tw_re, tw_im, tw_frac, half);
    return;
#else
    if (tw_frac <= 0 || tw_frac >= 63) {
        ff_simd_butterfly_q32_scalar(re1, im1, re2, im2, tw_re, tw_im, tw_frac, half);
        return;
    }
    int k = 0;
    for (; k + 4 <= half; k += 4) {
        __m256i vr1 = _mm256_cvtepi32_epi64(_mm_loadu_si128((const __m128i *)(re1 + k)));
        __m256i vi1 = _mm256_cvtepi32_epi64(_mm_loadu_si128((const __m128i *)(im1 + k)));
        __m256i vr2 = _mm256_cvtepi32_epi64(_mm_loadu_si128((const __m128i *)(re2 + k)));
        __m256i vi2 = _mm256_cvtepi32_epi64(_mm_loadu_si128((const __m128i *)(im2 + k)));
        __m256i vwr = _mm256_cvtepi32_epi64(_mm_loadu_si128((const __m128i *)(tw_re + k)));
        __m256i vwi = _mm256_cvtepi32_epi64(_mm_loadu_si128((const __m128i *)(tw_im + k)));

        __m256i tr = ff_avx2_rshift_round_epi64(
            _mm256_sub_epi64(_mm256_mul_epi32(vwr, vr2), _mm256_mul_epi32(vwi, vi2)), tw_frac);
        __m256i ti = ff_avx2_rshift_round_epi64(
            _mm256_add_epi64(_mm256_mul_epi32(vwr, vi2), _mm256_mul_epi32(vwi, vr2)), tw_frac);

        _mm_storeu_si128((__m128i *)(re1 + k), ff_avx2_sat32_from_epi64(_mm256_add_epi64(vr1, tr)));
        _mm_storeu_si128((__m128i *)(im1 + k), ff_avx2_sat32_from_epi64(_mm256_add_epi64(vi1, ti)));
        _mm_storeu_si128((__m128i *)(re2 + k), ff_avx2_sat32_from_epi64(_mm256_sub_epi64(vr1, tr)));
        _mm_storeu_si128((__m128i *)(im2 + k), ff_avx2_sat32_from_epi64(_mm256_sub_epi64(vi1, ti)));
    }
    for (; k < half; k++) {
        int32_t r1 = re1[k], i1 = im1[k], r2 = re2[k], i2 = im2[k];
        int32_t wr = tw_re[k], wi = tw_im[k];
        int64_t tr = ff_rshift_round64((int64_t)wr * (int64_t)r2 - (int64_t)wi * (int64_t)i2, tw_frac);
        int64_t ti = ff_rshift_round64((int64_t)wr * (int64_t)i2 + (int64_t)wi * (int64_t)r2, tw_frac);
        re1[k] = ff_sat32((int64_t)r1 + tr);
        im1[k] = ff_sat32((int64_t)i1 + ti);
        re2[k] = ff_sat32((int64_t)r1 - tr);
        im2[k] = ff_sat32((int64_t)i1 - ti);
    }
#endif
}

FF_INLINE void ff_simd_butterfly_q32_tw16_avx2(
    int32_t *re1, int32_t *im1, int32_t *re2, int32_t *im2,
    const int16_t *tw_re, const int16_t *tw_im, int tw_frac, int half
) {
#ifdef FF_TRACK_OVERFLOW
    ff_simd_butterfly_q32_tw16_scalar(re1, im1, re2, im2, tw_re, tw_im, tw_frac, half);
    return;
#else
    if (tw_frac <= 0 || tw_frac >= 63) {
        ff_simd_butterfly_q32_tw16_scalar(re1, im1, re2, im2, tw_re, tw_im, tw_frac, half);
        return;
    }
    int k = 0;
    for (; k + 4 <= half; k += 4) {
        __m256i vr1 = _mm256_cvtepi32_epi64(_mm_loadu_si128((const __m128i *)(re1 + k)));
        __m256i vi1 = _mm256_cvtepi32_epi64(_mm_loadu_si128((const __m128i *)(im1 + k)));
        __m256i vr2 = _mm256_cvtepi32_epi64(_mm_loadu_si128((const __m128i *)(re2 + k)));
        __m256i vi2 = _mm256_cvtepi32_epi64(_mm_loadu_si128((const __m128i *)(im2 + k)));
        __m256i vwr = _mm256_cvtepi16_epi64(_mm_loadl_epi64((const __m128i *)(tw_re + k)));
        __m256i vwi = _mm256_cvtepi16_epi64(_mm_loadl_epi64((const __m128i *)(tw_im + k)));

        __m256i tr = ff_avx2_rshift_round_epi64(
            _mm256_sub_epi64(_mm256_mul_epi32(vwr, vr2), _mm256_mul_epi32(vwi, vi2)), tw_frac);
        __m256i ti = ff_avx2_rshift_round_epi64(
            _mm256_add_epi64(_mm256_mul_epi32(vwr, vi2), _mm256_mul_epi32(vwi, vr2)), tw_frac);

        _mm_storeu_si128((__m128i *)(re1 + k), ff_avx2_sat32_from_epi64(_mm256_add_epi64(vr1, tr)));
        _mm_storeu_si128((__m128i *)(im1 + k), ff_avx2_sat32_from_epi64(_mm256_add_epi64(vi1, ti)));
        _mm_storeu_si128((__m128i *)(re2 + k), ff_avx2_sat32_from_epi64(_mm256_sub_epi64(vr1, tr)));
        _mm_storeu_si128((__m128i *)(im2 + k), ff_avx2_sat32_from_epi64(_mm256_sub_epi64(vi1, ti)));
    }
    for (; k < half; k++) {
        int32_t r1 = re1[k], i1 = im1[k], r2 = re2[k], i2 = im2[k];
        int32_t wr = (int32_t)tw_re[k], wi = (int32_t)tw_im[k];
        int64_t tr = ff_rshift_round64((int64_t)wr * (int64_t)r2 - (int64_t)wi * (int64_t)i2, tw_frac);
        int64_t ti = ff_rshift_round64((int64_t)wr * (int64_t)i2 + (int64_t)wi * (int64_t)r2, tw_frac);
        re1[k] = ff_sat32((int64_t)r1 + tr);
        im1[k] = ff_sat32((int64_t)i1 + ti);
        re2[k] = ff_sat32((int64_t)r1 - tr);
        im2[k] = ff_sat32((int64_t)i1 - ti);
    }
#endif
}

#ifdef __cplusplus
}
#endif

#endif /* FF_SIMD_AVX2_H */
