#ifndef FF_MATH_H
#define FF_MATH_H

#include "ff_fixed.h"

#ifdef __cplusplus
extern "C" {
#endif

FF_INLINE int32_t ff_fabs_q32(int32_t x, int in_frac, int out_frac) {
    int64_t v = (x == INT32_MIN) ? ((int64_t)INT32_MAX + 1) : ((x < 0) ? -(int64_t)x : (int64_t)x);
    return ff_convert_q32(v, in_frac, out_frac);
}

FF_INLINE int16_t ff_fabs_q16(int16_t x, int in_frac, int out_frac) {
    int64_t v = (x < 0) ? -(int64_t)x : (int64_t)x;
    return ff_convert_q16(v, in_frac, out_frac);
}

FF_INLINE int32_t ff_fmax_q32(int32_t a, int fa, int32_t b, int fb, int f_out) {
    if (ff_cmp_q(a, fa, b, fb) >= 0) {
        return ff_convert_q32(a, fa, f_out);
    }
    return ff_convert_q32(b, fb, f_out);
}

FF_INLINE int32_t ff_fmin_q32(int32_t a, int fa, int32_t b, int fb, int f_out) {
    if (ff_cmp_q(a, fa, b, fb) <= 0) {
        return ff_convert_q32(a, fa, f_out);
    }
    return ff_convert_q32(b, fb, f_out);
}

FF_INLINE int16_t ff_fmax_q16(int16_t a, int fa, int16_t b, int fb, int f_out) {
    if (ff_cmp_q(a, fa, b, fb) >= 0) {
        return ff_convert_q16(a, fa, f_out);
    }
    return ff_convert_q16(b, fb, f_out);
}

FF_INLINE int16_t ff_fmin_q16(int16_t a, int fa, int16_t b, int fb, int f_out) {
    if (ff_cmp_q(a, fa, b, fb) <= 0) {
        return ff_convert_q16(a, fa, f_out);
    }
    return ff_convert_q16(b, fb, f_out);
}

/* Integer square root on 64-bit unsigned integer (floor) */
FF_INLINE uint64_t ff_isqrt64(uint64_t n) {
    if (n == 0) return 0;
    uint64_t res = 0;
    uint64_t bit = (uint64_t)1 << 62;
    while (bit > n) {
        bit >>= 2;
    }
    while (bit != 0) {
        if (n >= res + bit) {
            n -= res + bit;
            res = (res >> 1) + bit;
        } else {
            res >>= 1;
        }
        bit >>= 2;
    }
    return res;
}

/* Fixed-point sqrt(x) for x >= 0. Uses 128-bit when available for extra rounding bit. */
FF_INLINE int32_t ff_sqrt_q32(int64_t x, int in_frac, int out_frac) {
    if (x <= 0) {
        if (x < 0) ff_record_overflow();
        return 0;
    }
    /* We want floor(sqrt(x * 2^(2*out_frac - in_frac)) + 0.5)
     * Compute sqrt at +2 shift bits (factor 4), i.e., extra 1 bit in root for rounding. */
    int target_shift = 2 * out_frac - in_frac + 2;
#if defined(__SIZEOF_INT128__)
    unsigned __int128 rad = (unsigned __int128)(uint64_t)x;
    if (target_shift >= 0) {
        if (target_shift >= 127) {
            ff_record_overflow();
            return INT32_MAX;
        }
        rad <<= target_shift;
    } else {
        rad >>= (-target_shift);
    }
    if (rad == 0) return 0;
    unsigned __int128 res = 0;
    unsigned __int128 bit = ((unsigned __int128)1) << 126;
    while (bit > rad) bit >>= 2;
    while (bit != 0) {
        if (rad >= res + bit) {
            rad -= res + bit;
            res = (res >> 1) + bit;
        } else {
            res >>= 1;
        }
        bit >>= 2;
    }
    uint64_t rounded = (uint64_t)((res + 1) >> 1);
    return ff_sat32((int64_t)rounded);
#else
    uint64_t rad = (uint64_t)x;
    int adj = 0;
    while (target_shift > 0 && rad <= (UINT64_MAX >> 2)) {
        rad <<= 2;
        target_shift -= 2;
        adj++;
    }
    uint64_t root = ff_isqrt64(rad);
    int rem = out_frac - (in_frac / 2) - adj;
    return ff_sat32(ff_rshift_round64((int64_t)root, -rem));
#endif
}

/* log2(x) in Q24 internal format -> converted to out_frac.
 * Polynomial for log2(1 + u), u in [0, 1) in Q30:
 * log2(1+u) = (((((c6*u + c5)*u + c4)*u + c3)*u + c2)*u + c1)*u */
FF_INLINE int32_t ff_log2_q32(int64_t x, int in_frac, int out_frac) {
    if (x <= 0) {
        ff_record_overflow();
        /* Return large negative value without UB */
        return ff_convert_q32(-(32LL << 24), 24, out_frac);
    }
    uint64_t ux = (uint64_t)x;
    int msb = 0;
    uint64_t tmp = ux;
    while (tmp > 1) {
        tmp >>= 1;
        msb++;
    }
    /* x_real = ux * 2^(-in_frac) = (ux * 2^(-msb)) * 2^(msb - in_frac) */
    int int_part = msb - in_frac;
    /* Normalize ux to Q30 in [1<<30, 2<<30) */
    uint64_t norm30;
    if (msb >= 30) {
        norm30 = ux >> (msb - 30);
    } else {
        norm30 = ux << (30 - msb);
    }
    uint64_t one30 = (uint64_t)1 << 30;
    uint64_t num = norm30 - one30;
    uint64_t den = norm30 + one30;
    int64_t t30 = (int64_t)(((num << 30) + (den >> 1)) / den); /* t in [0, 1/3) in Q30 */
    int64_t t2 = (t30 * t30 + (1LL << 29)) >> 30;             /* t^2 in Q30 */

    /* log2(m) = (2/ln 2) * (t + t^3/3 + t^5/5 + t^7/7 + t^9/9), coeffs in Q28 */
    const int64_t c1 = 774541002LL;
    const int64_t c3 = 258180334LL;
    const int64_t c5 = 154908200LL;
    const int64_t c7 = 110648715LL;
    const int64_t c9 =  86060111LL;

    int64_t p = c9;
    p = c7 + ((p * t2 + (1LL << 29)) >> 30);
    p = c5 + ((p * t2 + (1LL << 29)) >> 30);
    p = c3 + ((p * t2 + (1LL << 29)) >> 30);
    p = c1 + ((p * t2 + (1LL << 29)) >> 30);
    int64_t frac_q28 = (t30 * p + (1LL << 29)) >> 30;

    int64_t total_q24 = (int64_t)((uint64_t)(int64_t)int_part << 24) + ff_rshift_round64(frac_q28, 4);
    return ff_convert_q32(total_q24, 24, out_frac);
}

/* ln(x) = log2(x) * ln(2) */
FF_INLINE int32_t ff_log_q32(int64_t x, int in_frac, int out_frac) {
    int32_t l2 = ff_log2_q32(x, in_frac, 24);
    /* ln(2) in Q30 = 0.6931471805599453 * 2^30 = 744261118 */
    return ff_mul_q32(l2, 24, 744261118LL, 30, out_frac);
}

/* log10(x) = log2(x) * log10(2) */
FF_INLINE int32_t ff_log10_q32(int64_t x, int in_frac, int out_frac) {
    int32_t l2 = ff_log2_q32(x, in_frac, 24);
    /* log10(2) in Q30 = 0.3010299956639812 * 2^30 = 323228497 */
    return ff_mul_q32(l2, 24, 323228497LL, 30, out_frac);
}

/* 2^x in fixed-point */
FF_INLINE int32_t ff_exp2_q32(int64_t x, int in_frac, int out_frac) {
    /* Convert x to Q24 */
    int64_t x24 = ff_rshift_round64(x, in_frac - 24);
    /* Clamp extreme exponents to prevent overflow/underflow shifts */
    if (x24 >= ((int64_t)31 << 24)) {
        ff_record_overflow();
        return INT32_MAX;
    }
    if (x24 <= -((int64_t)32 << 24)) {
        return 0;
    }
    /* Split x24 = k + f, where k = floor(x24), f in [0, 1) in Q24 */
    int64_t k = (x24 >= 0) ? (x24 >> 24) : -((-x24 + ((1LL << 24) - 1)) >> 24);
    int64_t f30 = (x24 - (int64_t)((uint64_t)k << 24)) << 6; /* f in [0, 2^30) */

    /* Degree-6 polynomial for 2^f on [0, 1) in Q30 */
    const int64_t e0 = 1073741824LL; /* 1.0 * 2^30 */
    const int64_t e1 =  744261118LL; /* ln(2) * 2^30 */
    const int64_t e2 =  257941315LL; /* ln(2)^2 / 2 * 2^30 */
    const int64_t e3 =   59595035LL; /* ln(2)^3 / 6 * 2^30 */
    const int64_t e4 =   10326939LL; /* ln(2)^4 / 24 * 2^30 */
    const int64_t e5 =    1431618LL; /* ln(2)^5 / 120 * 2^30 */
    const int64_t e6 =     165386LL; /* ln(2)^6 / 720 * 2^30 */

    int64_t p = e6;
    p = e5 + ((p * f30 + (1LL << 29)) >> 30);
    p = e4 + ((p * f30 + (1LL << 29)) >> 30);
    p = e3 + ((p * f30 + (1LL << 29)) >> 30);
    p = e2 + ((p * f30 + (1LL << 29)) >> 30);
    p = e1 + ((p * f30 + (1LL << 29)) >> 30);
    p = e0 + ((p * f30 + (1LL << 29)) >> 30);

    /* Result is p * 2^(k - 30) -> want in out_frac */
    int shift = 30 - (int)k - out_frac;
    return ff_sat32(ff_rshift_round64(p, shift));
}

/* e^x = 2^(x * log2(e)) */
FF_INLINE int32_t ff_exp_q32(int64_t x, int in_frac, int out_frac) {
    /* log2(e) in Q30 = 1.4426950408889634 * 2^30 = 1549082005 */
    int64_t scaled = ff_mul_q64(x, in_frac, 1549082005LL, 30, 24);
    return ff_exp2_q32(scaled, 24, out_frac);
}

/* pow(base, exp) = exp2(exp * log2(base)) */
FF_INLINE int32_t ff_pow_q32(int64_t base, int fb, int64_t exp, int fe, int out_frac) {
    if (base == 0) {
        return (exp == 0) ? ff_convert_q32(1, 0, out_frac) : 0;
    }
    if (base < 0) {
        ff_record_overflow();
        return 0;
    }
    int32_t l2 = ff_log2_q32(base, fb, 24);
    int64_t prod = ff_mul_q64(exp, fe, l2, 24, 24);
    return ff_exp2_q32(prod, 24, out_frac);
}

/* sin(x) in fixed-point: range reduction to [-pi/2, pi/2] + odd polynomial */
FF_INLINE int32_t ff_sin_q32(int64_t x, int in_frac, int out_frac) {
    /* Convert x to Q26 radians */
    int64_t xr = ff_rshift_round64(x, in_frac - 26);
    /* pi/2 in Q26 = 1.5707963267948966 * 2^26 = 105414357 */
    /* 2*pi in Q26 = 421657428, pi in Q26 = 210828714 */
    const int64_t PI_Q26 = 210828714LL;
    const int64_t TWO_PI_Q26 = 421657428LL;
    const int64_t HALF_PI_Q26 = 105414357LL;

    xr = xr % TWO_PI_Q26;
    if (xr > PI_Q26) xr -= TWO_PI_Q26;
    if (xr < -PI_Q26) xr += TWO_PI_Q26;
    if (xr > HALF_PI_Q26) xr = PI_Q26 - xr;
    if (xr < -HALF_PI_Q26) xr = -PI_Q26 - xr;

    /* Scale xr from Q26 to Q30 */
    int64_t t = (int64_t)((uint64_t)xr << 4); /* |t| <= 1.5708 * 2^30 */
    int64_t t2 = (t * t + (1LL << 29)) >> 30; /* Q30 */

    /* sin(t) ~ t * (1 - t^2/6 + t^4/120 - t^6/5040 + t^8/362880) in Q30 */
    const int64_t s1 =  1073741824LL; /* 1.0 */
    const int64_t s3 =  -178956971LL; /* -1/6 */
    const int64_t s5 =     8947849LL; /* 1/120 */
    const int64_t s7 =     -213044LL; /* -1/5040 */
    const int64_t s9 =        2959LL; /* 1/362880 */

    int64_t p = s9;
    p = s7 + ((p * t2 + (1LL << 29)) >> 30);
    p = s5 + ((p * t2 + (1LL << 29)) >> 30);
    p = s3 + ((p * t2 + (1LL << 29)) >> 30);
    p = s1 + ((p * t2 + (1LL << 29)) >> 30);
    int64_t res30 = (t * p + (1LL << 29)) >> 30;
    if (res30 > (1LL << 30)) res30 = (1LL << 30);
    if (res30 < -(1LL << 30)) res30 = -(1LL << 30);
    return ff_convert_q32(res30, 30, out_frac);
}

FF_INLINE int32_t ff_cos_q32(int64_t x, int in_frac, int out_frac) {
    int64_t xr = ff_rshift_round64(x, in_frac - 26);
    const int64_t HALF_PI_Q26 = 105414357LL;
    return ff_sin_q32(xr + HALF_PI_Q26, 26, out_frac);
}

/* tanh(x) = (e^(2x) - 1) / (e^(2x) + 1), saturated for |x| >= 8 */
FF_INLINE int32_t ff_tanh_q32(int64_t x, int in_frac, int out_frac) {
    int64_t x24 = ff_rshift_round64(x, in_frac - 24);
    int64_t limit = (int64_t)8 << 24;
    if (x24 >= limit) return ff_convert_q32(1LL << 30, 30, out_frac);
    if (x24 <= -limit) return ff_convert_q32(-(1LL << 30), 30, out_frac);
    int neg = 0;
    if (x24 < 0) {
        neg = 1;
        x24 = -x24;
    }
    /* Compute e^(-2x) in Q28 (in [0, 1]) to avoid large exp overflow */
    int32_t em2x = ff_exp_q32(-(x24 << 1), 24, 28);
    int64_t one28 = 1LL << 28;
    int64_t num = one28 - em2x;
    int64_t den = one28 + em2x;
    int32_t res = ff_div_q32(num, 28, den, 28, out_frac);
    return neg ? -res : res;
}

#ifdef __cplusplus
}
#endif

#endif /* FF_MATH_H */
