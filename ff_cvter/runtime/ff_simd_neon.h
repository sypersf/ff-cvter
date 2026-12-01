#ifndef FF_SIMD_NEON_H
#define FF_SIMD_NEON_H

#include <arm_neon.h>
#include "ff_simd_scalar.h"

#ifdef __cplusplus
extern "C" {
#endif

FF_INLINE int64x2_t ff_neon_rshift_round_s64(int64x2_t x, int shift) {
    /* Valid for 0 < shift < 63; matches ff_rshift_round64 exactly */
    int64x2_t half = vdupq_n_s64((int64_t)1 << (shift - 1));
    int64x2_t sum = vaddq_s64(x, half);
    return vshlq_s64(sum, vdupq_n_s64(-shift));
}

FF_INLINE int64_t ff_neon_hsum_s64(int64x2_t v) {
    return vgetq_lane_s64(v, 0) + vgetq_lane_s64(v, 1);
}

FF_INLINE int64_t ff_simd_dot_q16_neon(const int16_t *a, const int16_t *b, int n) {
    int i = 0;
    int64x2_t acc0 = vdupq_n_s64(0);
    int64x2_t acc1 = vdupq_n_s64(0);
    for (; i + 8 <= n; i += 8) {
        int16x8_t va = vld1q_s16(a + i);
        int16x8_t vb = vld1q_s16(b + i);
        int32x4_t p_lo = vmull_s16(vget_low_s16(va), vget_low_s16(vb));
        int32x4_t p_hi = vmull_s16(vget_high_s16(va), vget_high_s16(vb));
        acc0 = vpadalq_s32(acc0, p_lo);
        acc1 = vpadalq_s32(acc1, p_hi);
    }
    int64_t acc = ff_neon_hsum_s64(vaddq_s64(acc0, acc1));
    for (; i < n; i++) {
        acc += (int64_t)a[i] * (int64_t)b[i];
    }
    return acc;
}

FF_INLINE int64_t ff_simd_dot_q32_neon(const int32_t *a, const int32_t *b, int n) {
    int i = 0;
    int64x2_t acc0 = vdupq_n_s64(0);
    int64x2_t acc1 = vdupq_n_s64(0);
    for (; i + 4 <= n; i += 4) {
        int32x4_t va = vld1q_s32(a + i);
        int32x4_t vb = vld1q_s32(b + i);
        acc0 = vmlal_s32(acc0, vget_low_s32(va), vget_low_s32(vb));
        acc1 = vmlal_s32(acc1, vget_high_s32(va), vget_high_s32(vb));
    }
    int64_t acc = ff_neon_hsum_s64(vaddq_s64(acc0, acc1));
    for (; i < n; i++) {
        acc += (int64_t)a[i] * (int64_t)b[i];
    }
    return acc;
}

FF_INLINE int64_t ff_simd_dot_rev_q16_neon(const int16_t *a, const int16_t *b, int n) {
    int i = 0;
    int64x2_t acc0 = vdupq_n_s64(0);
    int64x2_t acc1 = vdupq_n_s64(0);
    for (; i + 8 <= n; i += 8) {
        /* Load [a[-i-7], ..., a[-i]] and reverse to [a[-i], ..., a[-i-7]] */
        int16x8_t raw = vld1q_s16(a - i - 7);
        int16x8_t rev_halves = vrev64q_s16(raw);
        int16x8_t va = vcombine_s16(vget_high_s16(rev_halves), vget_low_s16(rev_halves));
        int16x8_t vb = vld1q_s16(b + i);
        int32x4_t p_lo = vmull_s16(vget_low_s16(va), vget_low_s16(vb));
        int32x4_t p_hi = vmull_s16(vget_high_s16(va), vget_high_s16(vb));
        acc0 = vpadalq_s32(acc0, p_lo);
        acc1 = vpadalq_s32(acc1, p_hi);
    }
    int64_t acc = ff_neon_hsum_s64(vaddq_s64(acc0, acc1));
    for (; i < n; i++) {
        acc += (int64_t)a[-i] * (int64_t)b[i];
    }
    return acc;
}

FF_INLINE int64_t ff_simd_dot_rev_q32_neon(const int32_t *a, const int32_t *b, int n) {
    int i = 0;
    int64x2_t acc0 = vdupq_n_s64(0);
    int64x2_t acc1 = vdupq_n_s64(0);
    for (; i + 4 <= n; i += 4) {
        int32x4_t raw = vld1q_s32(a - i - 3);
        int32x4_t rev_halves = vrev64q_s32(raw);
        int32x4_t va = vcombine_s32(vget_high_s32(rev_halves), vget_low_s32(rev_halves));
        int32x4_t vb = vld1q_s32(b + i);
        acc0 = vmlal_s32(acc0, vget_low_s32(va), vget_low_s32(vb));
        acc1 = vmlal_s32(acc1, vget_high_s32(va), vget_high_s32(vb));
    }
    int64_t acc = ff_neon_hsum_s64(vaddq_s64(acc0, acc1));
    for (; i < n; i++) {
        acc += (int64_t)a[-i] * (int64_t)b[i];
    }
    return acc;
}

FF_INLINE int64_t ff_simd_dot_scaled_q32_neon(const int32_t *a, const int32_t *b, int n, int rshift) {
    if (rshift <= 0 || rshift >= 63) {
        return ff_simd_dot_scaled_q32_scalar(a, b, n, rshift);
    }
    int i = 0;
    int64x2_t acc0 = vdupq_n_s64(0);
    int64x2_t acc1 = vdupq_n_s64(0);
    for (; i + 4 <= n; i += 4) {
        int32x4_t va = vld1q_s32(a + i);
        int32x4_t vb = vld1q_s32(b + i);
        int64x2_t p_lo = vmull_s32(vget_low_s32(va), vget_low_s32(vb));
        int64x2_t p_hi = vmull_s32(vget_high_s32(va), vget_high_s32(vb));
        acc0 = vaddq_s64(acc0, ff_neon_rshift_round_s64(p_lo, rshift));
        acc1 = vaddq_s64(acc1, ff_neon_rshift_round_s64(p_hi, rshift));
    }
    int64_t acc = ff_neon_hsum_s64(vaddq_s64(acc0, acc1));
    for (; i < n; i++) {
        acc += ff_rshift_round64((int64_t)a[i] * (int64_t)b[i], rshift);
    }
    return acc;
}

FF_INLINE int64_t ff_simd_dot_rev_scaled_q32_neon(const int32_t *a, const int32_t *b, int n, int rshift) {
    if (rshift <= 0 || rshift >= 63) {
        return ff_simd_dot_rev_scaled_q32_scalar(a, b, n, rshift);
    }
    int i = 0;
    int64x2_t acc0 = vdupq_n_s64(0);
    int64x2_t acc1 = vdupq_n_s64(0);
    for (; i + 4 <= n; i += 4) {
        int32x4_t raw = vld1q_s32(a - i - 3);
        int32x4_t rev_halves = vrev64q_s32(raw);
        int32x4_t va = vcombine_s32(vget_high_s32(rev_halves), vget_low_s32(rev_halves));
        int32x4_t vb = vld1q_s32(b + i);
        int64x2_t p_lo = vmull_s32(vget_low_s32(va), vget_low_s32(vb));
        int64x2_t p_hi = vmull_s32(vget_high_s32(va), vget_high_s32(vb));
        acc0 = vaddq_s64(acc0, ff_neon_rshift_round_s64(p_lo, rshift));
        acc1 = vaddq_s64(acc1, ff_neon_rshift_round_s64(p_hi, rshift));
    }
    int64_t acc = ff_neon_hsum_s64(vaddq_s64(acc0, acc1));
    for (; i < n; i++) {
        acc += ff_rshift_round64((int64_t)a[-i] * (int64_t)b[i], rshift);
    }
    return acc;
}

FF_INLINE void ff_simd_vscale_q16_neon(int16_t *out, const int16_t *in, int16_t gain, int shift, int n) {
#ifdef FF_TRACK_OVERFLOW
    ff_simd_vscale_q16_scalar(out, in, gain, shift, n);
    return;
#else
    if (shift <= 0 || shift >= 31) {
        ff_simd_vscale_q16_scalar(out, in, gain, shift, n);
        return;
    }
    int i = 0;
    int16x4_t vgain4 = vdup_n_s16(gain);
    int32x4_t vhalf = vdupq_n_s32((int32_t)1 << (shift - 1));
    int32x4_t vneg_shift = vdupq_n_s32(-shift);
    for (; i + 8 <= n; i += 8) {
        int16x8_t vin = vld1q_s16(in + i);
        int32x4_t p_lo = vmull_s16(vget_low_s16(vin), vgain4);
        int32x4_t p_hi = vmull_s16(vget_high_s16(vin), vgain4);
        int32x4_t s_lo = vshlq_s32(vaddq_s32(p_lo, vhalf), vneg_shift);
        int32x4_t s_hi = vshlq_s32(vaddq_s32(p_hi, vhalf), vneg_shift);
        int16x8_t packed = vcombine_s16(vqmovn_s32(s_lo), vqmovn_s32(s_hi));
        vst1q_s16(out + i, packed);
    }
    for (; i < n; i++) {
        int64_t prod = (int64_t)in[i] * (int64_t)gain;
        out[i] = ff_sat16(ff_rshift_round64(prod, shift));
    }
#endif
}

FF_INLINE void ff_simd_vscale_q32_neon(int32_t *out, const int32_t *in, int32_t gain, int shift, int n) {
#ifdef FF_TRACK_OVERFLOW
    ff_simd_vscale_q32_scalar(out, in, gain, shift, n);
    return;
#else
    if (shift <= 0 || shift >= 63) {
        ff_simd_vscale_q32_scalar(out, in, gain, shift, n);
        return;
    }
    int i = 0;
    int32x2_t vgain2 = vdup_n_s32(gain);
    for (; i + 4 <= n; i += 4) {
        int32x4_t vin = vld1q_s32(in + i);
        int64x2_t p_lo = vmull_s32(vget_low_s32(vin), vgain2);
        int64x2_t p_hi = vmull_s32(vget_high_s32(vin), vgain2);
        int64x2_t s_lo = ff_neon_rshift_round_s64(p_lo, shift);
        int64x2_t s_hi = ff_neon_rshift_round_s64(p_hi, shift);
        int32x4_t packed = vcombine_s32(vqmovn_s64(s_lo), vqmovn_s64(s_hi));
        vst1q_s32(out + i, packed);
    }
    for (; i < n; i++) {
        int64_t prod = (int64_t)in[i] * (int64_t)gain;
        out[i] = ff_sat32(ff_rshift_round64(prod, shift));
    }
#endif
}

FF_INLINE void ff_simd_vadd_q16_neon(
    int16_t *out, const int16_t *a, const int16_t *b, int fa, int fb, int fout, int n
) {
#ifdef FF_TRACK_OVERFLOW
    ff_simd_vadd_q16_scalar(out, a, b, fa, fb, fout, n);
    return;
#else
    if (fa == fb && fb == fout) {
        int i = 0;
        for (; i + 8 <= n; i += 8) {
            int16x8_t va = vld1q_s16(a + i);
            int16x8_t vb = vld1q_s16(b + i);
            vst1q_s16(out + i, vqaddq_s16(va, vb));
        }
        for (; i < n; i++) {
            out[i] = ff_sat16((int64_t)a[i] + (int64_t)b[i]);
        }
    } else {
        ff_simd_vadd_q16_scalar(out, a, b, fa, fb, fout, n);
    }
#endif
}

FF_INLINE void ff_simd_vadd_q32_neon(
    int32_t *out, const int32_t *a, const int32_t *b, int fa, int fb, int fout, int n
) {
#ifdef FF_TRACK_OVERFLOW
    ff_simd_vadd_q32_scalar(out, a, b, fa, fb, fout, n);
    return;
#else
    if (fa == fb && fb == fout) {
        int i = 0;
        for (; i + 4 <= n; i += 4) {
            int32x4_t va = vld1q_s32(a + i);
            int32x4_t vb = vld1q_s32(b + i);
            vst1q_s32(out + i, vqaddq_s32(va, vb));
        }
        for (; i < n; i++) {
            out[i] = ff_sat32((int64_t)a[i] + (int64_t)b[i]);
        }
    } else {
        ff_simd_vadd_q32_scalar(out, a, b, fa, fb, fout, n);
    }
#endif
}

FF_INLINE void ff_simd_vsub_q16_neon(
    int16_t *out, const int16_t *a, const int16_t *b, int fa, int fb, int fout, int n
) {
#ifdef FF_TRACK_OVERFLOW
    ff_simd_vsub_q16_scalar(out, a, b, fa, fb, fout, n);
    return;
#else
    if (fa == fb && fb == fout) {
        int i = 0;
        for (; i + 8 <= n; i += 8) {
            int16x8_t va = vld1q_s16(a + i);
            int16x8_t vb = vld1q_s16(b + i);
            vst1q_s16(out + i, vqsubq_s16(va, vb));
        }
        for (; i < n; i++) {
            out[i] = ff_sat16((int64_t)a[i] - (int64_t)b[i]);
        }
    } else {
        ff_simd_vsub_q16_scalar(out, a, b, fa, fb, fout, n);
    }
#endif
}

FF_INLINE void ff_simd_vsub_q32_neon(
    int32_t *out, const int32_t *a, const int32_t *b, int fa, int fb, int fout, int n
) {
#ifdef FF_TRACK_OVERFLOW
    ff_simd_vsub_q32_scalar(out, a, b, fa, fb, fout, n);
    return;
#else
    if (fa == fb && fb == fout) {
        int i = 0;
        for (; i + 4 <= n; i += 4) {
            int32x4_t va = vld1q_s32(a + i);
            int32x4_t vb = vld1q_s32(b + i);
            vst1q_s32(out + i, vqsubq_s32(va, vb));
        }
        for (; i < n; i++) {
            out[i] = ff_sat32((int64_t)a[i] - (int64_t)b[i]);
        }
    } else {
        ff_simd_vsub_q32_scalar(out, a, b, fa, fb, fout, n);
    }
#endif
}

FF_INLINE void ff_simd_vmul_q16_neon(int16_t *out, const int16_t *a, const int16_t *b, int shift, int n) {
#ifdef FF_TRACK_OVERFLOW
    ff_simd_vmul_q16_scalar(out, a, b, shift, n);
    return;
#else
    if (shift <= 0 || shift >= 31) {
        ff_simd_vmul_q16_scalar(out, a, b, shift, n);
        return;
    }
    int i = 0;
    int32x4_t vhalf = vdupq_n_s32((int32_t)1 << (shift - 1));
    int32x4_t vneg_shift = vdupq_n_s32(-shift);
    for (; i + 8 <= n; i += 8) {
        int16x8_t va = vld1q_s16(a + i);
        int16x8_t vb = vld1q_s16(b + i);
        int32x4_t p_lo = vmull_s16(vget_low_s16(va), vget_low_s16(vb));
        int32x4_t p_hi = vmull_s16(vget_high_s16(va), vget_high_s16(vb));
        int32x4_t s_lo = vshlq_s32(vaddq_s32(p_lo, vhalf), vneg_shift);
        int32x4_t s_hi = vshlq_s32(vaddq_s32(p_hi, vhalf), vneg_shift);
        vst1q_s16(out + i, vcombine_s16(vqmovn_s32(s_lo), vqmovn_s32(s_hi)));
    }
    for (; i < n; i++) {
        int64_t prod = (int64_t)a[i] * (int64_t)b[i];
        out[i] = ff_sat16(ff_rshift_round64(prod, shift));
    }
#endif
}

FF_INLINE void ff_simd_vmul_q32_neon(int32_t *out, const int32_t *a, const int32_t *b, int shift, int n) {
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
        int32x4_t va = vld1q_s32(a + i);
        int32x4_t vb = vld1q_s32(b + i);
        int64x2_t p_lo = vmull_s32(vget_low_s32(va), vget_low_s32(vb));
        int64x2_t p_hi = vmull_s32(vget_high_s32(va), vget_high_s32(vb));
        int64x2_t s_lo = ff_neon_rshift_round_s64(p_lo, shift);
        int64x2_t s_hi = ff_neon_rshift_round_s64(p_hi, shift);
        vst1q_s32(out + i, vcombine_s32(vqmovn_s64(s_lo), vqmovn_s64(s_hi)));
    }
    for (; i < n; i++) {
        int64_t prod = (int64_t)a[i] * (int64_t)b[i];
        out[i] = ff_sat32(ff_rshift_round64(prod, shift));
    }
#endif
}

FF_INLINE void ff_simd_vaxpy_q16_neon(int16_t *out, const int16_t *in, int16_t gain, int shift, int n) {
#ifdef FF_TRACK_OVERFLOW
    ff_simd_vaxpy_q16_scalar(out, in, gain, shift, n);
    return;
#else
    if (shift <= 0 || shift >= 31) {
        ff_simd_vaxpy_q16_scalar(out, in, gain, shift, n);
        return;
    }
    int i = 0;
    int16x4_t vgain4 = vdup_n_s16(gain);
    int32x4_t vhalf = vdupq_n_s32((int32_t)1 << (shift - 1));
    int32x4_t vneg_shift = vdupq_n_s32(-shift);
    for (; i + 8 <= n; i += 8) {
        int16x8_t vin = vld1q_s16(in + i);
        int16x8_t vout = vld1q_s16(out + i);
        int32x4_t p_lo = vmull_s16(vget_low_s16(vin), vgain4);
        int32x4_t p_hi = vmull_s16(vget_high_s16(vin), vgain4);
        int32x4_t s_lo = vshlq_s32(vaddq_s32(p_lo, vhalf), vneg_shift);
        int32x4_t s_hi = vshlq_s32(vaddq_s32(p_hi, vhalf), vneg_shift);
        /* Widen vout to s32 before adding s_lo/s_hi so saturation matches ff_sat16(out[i] + scaled) */
        int32x4_t sum_lo = vaddw_s16(s_lo, vget_low_s16(vout));
        int32x4_t sum_hi = vaddw_s16(s_hi, vget_high_s16(vout));
        vst1q_s16(out + i, vcombine_s16(vqmovn_s32(sum_lo), vqmovn_s32(sum_hi)));
    }
    for (; i < n; i++) {
        int64_t prod = (int64_t)in[i] * (int64_t)gain;
        int64_t scaled = ff_rshift_round64(prod, shift);
        out[i] = ff_sat16((int64_t)out[i] + scaled);
    }
#endif
}

FF_INLINE void ff_simd_vaxpy_q32_neon(int32_t *out, const int32_t *in, int32_t gain, int shift, int n) {
#ifdef FF_TRACK_OVERFLOW
    ff_simd_vaxpy_q32_scalar(out, in, gain, shift, n);
    return;
#else
    if (shift <= 0 || shift >= 63) {
        ff_simd_vaxpy_q32_scalar(out, in, gain, shift, n);
        return;
    }
    int i = 0;
    int32x2_t vgain2 = vdup_n_s32(gain);
    for (; i + 4 <= n; i += 4) {
        int32x4_t vin = vld1q_s32(in + i);
        int32x4_t vout = vld1q_s32(out + i);
        int64x2_t p_lo = vmull_s32(vget_low_s32(vin), vgain2);
        int64x2_t p_hi = vmull_s32(vget_high_s32(vin), vgain2);
        int64x2_t s_lo = ff_neon_rshift_round_s64(p_lo, shift);
        int64x2_t s_hi = ff_neon_rshift_round_s64(p_hi, shift);
        int64x2_t sum_lo = vaddw_s32(s_lo, vget_low_s32(vout));
        int64x2_t sum_hi = vaddw_s32(s_hi, vget_high_s32(vout));
        vst1q_s32(out + i, vcombine_s32(vqmovn_s64(sum_lo), vqmovn_s64(sum_hi)));
    }
    for (; i < n; i++) {
        int64_t prod = (int64_t)in[i] * (int64_t)gain;
        int64_t scaled = ff_rshift_round64(prod, shift);
        out[i] = ff_sat32((int64_t)out[i] + scaled);
    }
#endif
}

FF_INLINE void ff_simd_vclamp_q16_neon(int16_t *out, const int16_t *in, int16_t lo, int16_t hi, int n) {
    int i = 0;
    int16x8_t vlo = vdupq_n_s16(lo);
    int16x8_t vhi = vdupq_n_s16(hi);
    for (; i + 8 <= n; i += 8) {
        int16x8_t v = vld1q_s16(in + i);
        v = vmaxq_s16(v, vlo);
        v = vminq_s16(v, vhi);
        vst1q_s16(out + i, v);
    }
    for (; i < n; i++) {
        int16_t v = in[i];
        if (v < lo) v = lo;
        if (v > hi) v = hi;
        out[i] = v;
    }
}

FF_INLINE void ff_simd_vclamp_q32_neon(int32_t *out, const int32_t *in, int32_t lo, int32_t hi, int n) {
    int i = 0;
    int32x4_t vlo = vdupq_n_s32(lo);
    int32x4_t vhi = vdupq_n_s32(hi);
    for (; i + 4 <= n; i += 4) {
        int32x4_t v = vld1q_s32(in + i);
        v = vmaxq_s32(v, vlo);
        v = vminq_s32(v, vhi);
        vst1q_s32(out + i, v);
    }
    for (; i < n; i++) {
        int32_t v = in[i];
        if (v < lo) v = lo;
        if (v > hi) v = hi;
        out[i] = v;
    }
}

FF_INLINE void ff_simd_butterfly_q32_neon(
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
        int32x4_t vr1 = vld1q_s32(re1 + k);
        int32x4_t vi1 = vld1q_s32(im1 + k);
        int32x4_t vr2 = vld1q_s32(re2 + k);
        int32x4_t vi2 = vld1q_s32(im2 + k);
        int32x4_t vwr = vld1q_s32(tw_re + k);
        int32x4_t vwi = vld1q_s32(tw_im + k);

        int64x2_t tr_lo = ff_neon_rshift_round_s64(
            vsubq_s64(vmull_s32(vget_low_s32(vwr), vget_low_s32(vr2)),
                      vmull_s32(vget_low_s32(vwi), vget_low_s32(vi2))),
            tw_frac);
        int64x2_t tr_hi = ff_neon_rshift_round_s64(
            vsubq_s64(vmull_s32(vget_high_s32(vwr), vget_high_s32(vr2)),
                      vmull_s32(vget_high_s32(vwi), vget_high_s32(vi2))),
            tw_frac);
        int64x2_t ti_lo = ff_neon_rshift_round_s64(
            vaddq_s64(vmull_s32(vget_low_s32(vwr), vget_low_s32(vi2)),
                      vmull_s32(vget_low_s32(vwi), vget_low_s32(vr2))),
            tw_frac);
        int64x2_t ti_hi = ff_neon_rshift_round_s64(
            vaddq_s64(vmull_s32(vget_high_s32(vwr), vget_high_s32(vi2)),
                      vmull_s32(vget_high_s32(vwi), vget_high_s32(vr2))),
            tw_frac);

        int64x2_t r1_lo = vmovl_s32(vget_low_s32(vr1));
        int64x2_t r1_hi = vmovl_s32(vget_high_s32(vr1));
        int64x2_t i1_lo = vmovl_s32(vget_low_s32(vi1));
        int64x2_t i1_hi = vmovl_s32(vget_high_s32(vi1));

        vst1q_s32(re1 + k, vcombine_s32(vqmovn_s64(vaddq_s64(r1_lo, tr_lo)), vqmovn_s64(vaddq_s64(r1_hi, tr_hi))));
        vst1q_s32(im1 + k, vcombine_s32(vqmovn_s64(vaddq_s64(i1_lo, ti_lo)), vqmovn_s64(vaddq_s64(i1_hi, ti_hi))));
        vst1q_s32(re2 + k, vcombine_s32(vqmovn_s64(vsubq_s64(r1_lo, tr_lo)), vqmovn_s64(vsubq_s64(r1_hi, tr_hi))));
        vst1q_s32(im2 + k, vcombine_s32(vqmovn_s64(vsubq_s64(i1_lo, ti_lo)), vqmovn_s64(vsubq_s64(i1_hi, ti_hi))));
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

FF_INLINE void ff_simd_butterfly_q32_tw16_neon(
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
        int32x4_t vr1 = vld1q_s32(re1 + k);
        int32x4_t vi1 = vld1q_s32(im1 + k);
        int32x4_t vr2 = vld1q_s32(re2 + k);
        int32x4_t vi2 = vld1q_s32(im2 + k);
        int32x4_t vwr = vmovl_s16(vld1_s16(tw_re + k));
        int32x4_t vwi = vmovl_s16(vld1_s16(tw_im + k));

        int64x2_t tr_lo = ff_neon_rshift_round_s64(
            vsubq_s64(vmull_s32(vget_low_s32(vwr), vget_low_s32(vr2)),
                      vmull_s32(vget_low_s32(vwi), vget_low_s32(vi2))),
            tw_frac);
        int64x2_t tr_hi = ff_neon_rshift_round_s64(
            vsubq_s64(vmull_s32(vget_high_s32(vwr), vget_high_s32(vr2)),
                      vmull_s32(vget_high_s32(vwi), vget_high_s32(vi2))),
            tw_frac);
        int64x2_t ti_lo = ff_neon_rshift_round_s64(
            vaddq_s64(vmull_s32(vget_low_s32(vwr), vget_low_s32(vi2)),
                      vmull_s32(vget_low_s32(vwi), vget_low_s32(vr2))),
            tw_frac);
        int64x2_t ti_hi = ff_neon_rshift_round_s64(
            vaddq_s64(vmull_s32(vget_high_s32(vwr), vget_high_s32(vi2)),
                      vmull_s32(vget_high_s32(vwi), vget_high_s32(vr2))),
            tw_frac);

        int64x2_t r1_lo = vmovl_s32(vget_low_s32(vr1));
        int64x2_t r1_hi = vmovl_s32(vget_high_s32(vr1));
        int64x2_t i1_lo = vmovl_s32(vget_low_s32(vi1));
        int64x2_t i1_hi = vmovl_s32(vget_high_s32(vi1));

        vst1q_s32(re1 + k, vcombine_s32(vqmovn_s64(vaddq_s64(r1_lo, tr_lo)), vqmovn_s64(vaddq_s64(r1_hi, tr_hi))));
        vst1q_s32(im1 + k, vcombine_s32(vqmovn_s64(vaddq_s64(i1_lo, ti_lo)), vqmovn_s64(vaddq_s64(i1_hi, ti_hi))));
        vst1q_s32(re2 + k, vcombine_s32(vqmovn_s64(vsubq_s64(r1_lo, tr_lo)), vqmovn_s64(vsubq_s64(r1_hi, tr_hi))));
        vst1q_s32(im2 + k, vcombine_s32(vqmovn_s64(vsubq_s64(i1_lo, ti_lo)), vqmovn_s64(vsubq_s64(i1_hi, ti_hi))));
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

#endif /* FF_SIMD_NEON_H */
