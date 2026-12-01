#ifndef FF_SIMD_SCALAR_H
#define FF_SIMD_SCALAR_H

#include "ff_fixed.h"

#ifdef __cplusplus
extern "C" {
#endif

FF_INLINE int64_t ff_simd_dot_q16_scalar(const int16_t *a, const int16_t *b, int n) {
    int64_t acc = 0;
    for (int i = 0; i < n; i++) {
        acc += (int64_t)a[i] * (int64_t)b[i];
    }
    return acc;
}

FF_INLINE int64_t ff_simd_dot_q32_scalar(const int32_t *a, const int32_t *b, int n) {
    int64_t acc = 0;
    for (int i = 0; i < n; i++) {
        acc += (int64_t)a[i] * (int64_t)b[i];
    }
    return acc;
}

/* Reverse-indexed dot product: sum_{i=0}^{n-1} a[-i] * b[i] (FIR delay-line convolution) */
FF_INLINE int64_t ff_simd_dot_rev_q16_scalar(const int16_t *a, const int16_t *b, int n) {
    int64_t acc = 0;
    for (int i = 0; i < n; i++) {
        acc += (int64_t)a[-i] * (int64_t)b[i];
    }
    return acc;
}

FF_INLINE int64_t ff_simd_dot_rev_q32_scalar(const int32_t *a, const int32_t *b, int n) {
    int64_t acc = 0;
    for (int i = 0; i < n; i++) {
        acc += (int64_t)a[-i] * (int64_t)b[i];
    }
    return acc;
}

FF_INLINE int64_t ff_simd_dot_scaled_q32_scalar(const int32_t *a, const int32_t *b, int n, int rshift) {
    int64_t acc = 0;
    for (int i = 0; i < n; i++) {
        acc += ff_rshift_round64((int64_t)a[i] * (int64_t)b[i], rshift);
    }
    return acc;
}

FF_INLINE int64_t ff_simd_dot_rev_scaled_q32_scalar(const int32_t *a, const int32_t *b, int n, int rshift) {
    int64_t acc = 0;
    for (int i = 0; i < n; i++) {
        acc += ff_rshift_round64((int64_t)a[-i] * (int64_t)b[i], rshift);
    }
    return acc;
}

FF_INLINE void ff_simd_vscale_q16_scalar(int16_t *out, const int16_t *in, int16_t gain, int shift, int n) {
    for (int i = 0; i < n; i++) {
        int64_t prod = (int64_t)in[i] * (int64_t)gain;
        out[i] = ff_sat16(ff_rshift_round64(prod, shift));
    }
}

FF_INLINE void ff_simd_vscale_q32_scalar(int32_t *out, const int32_t *in, int32_t gain, int shift, int n) {
    for (int i = 0; i < n; i++) {
        int64_t prod = (int64_t)in[i] * (int64_t)gain;
        out[i] = ff_sat32(ff_rshift_round64(prod, shift));
    }
}

FF_INLINE void ff_simd_vadd_q16_scalar(
    int16_t *out, const int16_t *a, const int16_t *b, int fa, int fb, int fout, int n
) {
    if (fa == fb && fb == fout) {
        for (int i = 0; i < n; i++) {
            out[i] = ff_sat16((int64_t)a[i] + (int64_t)b[i]);
        }
    } else {
        for (int i = 0; i < n; i++) {
            out[i] = ff_add_q16(a[i], fa, b[i], fb, fout);
        }
    }
}

FF_INLINE void ff_simd_vadd_q32_scalar(
    int32_t *out, const int32_t *a, const int32_t *b, int fa, int fb, int fout, int n
) {
    if (fa == fb && fb == fout) {
        for (int i = 0; i < n; i++) {
            out[i] = ff_sat32((int64_t)a[i] + (int64_t)b[i]);
        }
    } else {
        for (int i = 0; i < n; i++) {
            out[i] = ff_add_q32(a[i], fa, b[i], fb, fout);
        }
    }
}

FF_INLINE void ff_simd_vsub_q16_scalar(
    int16_t *out, const int16_t *a, const int16_t *b, int fa, int fb, int fout, int n
) {
    if (fa == fb && fb == fout) {
        for (int i = 0; i < n; i++) {
            out[i] = ff_sat16((int64_t)a[i] - (int64_t)b[i]);
        }
    } else {
        for (int i = 0; i < n; i++) {
            out[i] = ff_sub_q16(a[i], fa, b[i], fb, fout);
        }
    }
}

FF_INLINE void ff_simd_vsub_q32_scalar(
    int32_t *out, const int32_t *a, const int32_t *b, int fa, int fb, int fout, int n
) {
    if (fa == fb && fb == fout) {
        for (int i = 0; i < n; i++) {
            out[i] = ff_sat32((int64_t)a[i] - (int64_t)b[i]);
        }
    } else {
        for (int i = 0; i < n; i++) {
            out[i] = ff_sub_q32(a[i], fa, b[i], fb, fout);
        }
    }
}

FF_INLINE void ff_simd_vmul_q16_scalar(int16_t *out, const int16_t *a, const int16_t *b, int shift, int n) {
    for (int i = 0; i < n; i++) {
        int64_t prod = (int64_t)a[i] * (int64_t)b[i];
        out[i] = ff_sat16(ff_rshift_round64(prod, shift));
    }
}

FF_INLINE void ff_simd_vmul_q32_scalar(int32_t *out, const int32_t *a, const int32_t *b, int shift, int n) {
    for (int i = 0; i < n; i++) {
        int64_t prod = (int64_t)a[i] * (int64_t)b[i];
        out[i] = ff_sat32(ff_rshift_round64(prod, shift));
    }
}

FF_INLINE void ff_simd_vaxpy_q16_scalar(int16_t *out, const int16_t *in, int16_t gain, int shift, int n) {
    for (int i = 0; i < n; i++) {
        int64_t prod = (int64_t)in[i] * (int64_t)gain;
        int64_t scaled = ff_rshift_round64(prod, shift);
        out[i] = ff_sat16((int64_t)out[i] + scaled);
    }
}

FF_INLINE void ff_simd_vaxpy_q32_scalar(int32_t *out, const int32_t *in, int32_t gain, int shift, int n) {
    for (int i = 0; i < n; i++) {
        int64_t prod = (int64_t)in[i] * (int64_t)gain;
        int64_t scaled = ff_rshift_round64(prod, shift);
        out[i] = ff_sat32((int64_t)out[i] + scaled);
    }
}

FF_INLINE void ff_simd_vclamp_q16_scalar(int16_t *out, const int16_t *in, int16_t lo, int16_t hi, int n) {
    for (int i = 0; i < n; i++) {
        int16_t v = in[i];
        if (v < lo) v = lo;
        if (v > hi) v = hi;
        out[i] = v;
    }
}

FF_INLINE void ff_simd_vclamp_q32_scalar(int32_t *out, const int32_t *in, int32_t lo, int32_t hi, int n) {
    for (int i = 0; i < n; i++) {
        int32_t v = in[i];
        if (v < lo) v = lo;
        if (v > hi) v = hi;
        out[i] = v;
    }
}

FF_INLINE void ff_simd_butterfly_q32_scalar(
    int32_t *re1, int32_t *im1, int32_t *re2, int32_t *im2,
    const int32_t *tw_re, const int32_t *tw_im, int tw_frac, int half
) {
    for (int k = 0; k < half; k++) {
        int32_t r1 = re1[k];
        int32_t i1 = im1[k];
        int32_t r2 = re2[k];
        int32_t i2 = im2[k];
        int32_t wr = tw_re[k];
        int32_t wi = tw_im[k];
        int64_t tr = ff_rshift_round64((int64_t)wr * (int64_t)r2 - (int64_t)wi * (int64_t)i2, tw_frac);
        int64_t ti = ff_rshift_round64((int64_t)wr * (int64_t)i2 + (int64_t)wi * (int64_t)r2, tw_frac);
        re1[k] = ff_sat32((int64_t)r1 + tr);
        im1[k] = ff_sat32((int64_t)i1 + ti);
        re2[k] = ff_sat32((int64_t)r1 - tr);
        im2[k] = ff_sat32((int64_t)i1 - ti);
    }
}

FF_INLINE void ff_simd_butterfly_q32_tw16_scalar(
    int32_t *re1, int32_t *im1, int32_t *re2, int32_t *im2,
    const int16_t *tw_re, const int16_t *tw_im, int tw_frac, int half
) {
    for (int k = 0; k < half; k++) {
        int32_t r1 = re1[k];
        int32_t i1 = im1[k];
        int32_t r2 = re2[k];
        int32_t i2 = im2[k];
        int32_t wr = (int32_t)tw_re[k];
        int32_t wi = (int32_t)tw_im[k];
        int64_t tr = ff_rshift_round64((int64_t)wr * (int64_t)r2 - (int64_t)wi * (int64_t)i2, tw_frac);
        int64_t ti = ff_rshift_round64((int64_t)wr * (int64_t)i2 + (int64_t)wi * (int64_t)r2, tw_frac);
        re1[k] = ff_sat32((int64_t)r1 + tr);
        im1[k] = ff_sat32((int64_t)i1 + ti);
        re2[k] = ff_sat32((int64_t)r1 - tr);
        im2[k] = ff_sat32((int64_t)i1 - ti);
    }
}

#ifdef __cplusplus
}
#endif

#endif /* FF_SIMD_SCALAR_H */
