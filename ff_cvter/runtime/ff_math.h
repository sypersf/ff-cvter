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

/* Internal high-precision log2(x) in Q28 for x > 0. */
FF_INLINE int64_t ff_log2_internal_q28(int64_t x, int in_frac) {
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

    /* log2(m) = (2/ln 2) * (t + t^3/3 + ... + t^11/11), coeffs in Q28 */
    const int64_t c1  = 774541002LL;
    const int64_t c3  = 258180334LL;
    const int64_t c5  = 154908200LL;
    const int64_t c7  = 110648715LL;
    const int64_t c9  =  86060111LL;
    const int64_t c11 =  70412818LL;

    int64_t p = c11;
    p = c9 + ((p * t2 + (1LL << 29)) >> 30);
    p = c7 + ((p * t2 + (1LL << 29)) >> 30);
    p = c5 + ((p * t2 + (1LL << 29)) >> 30);
    p = c3 + ((p * t2 + (1LL << 29)) >> 30);
    p = c1 + ((p * t2 + (1LL << 29)) >> 30);
    int64_t frac_q28 = (t30 * p + (1LL << 29)) >> 30;

    return (int64_t)((uint64_t)(int64_t)int_part << 28) + frac_q28;
}

FF_INLINE int32_t ff_log2_q32(int64_t x, int in_frac, int out_frac) {
#ifdef FF_PROPAGATE_INF
    if (x == INT32_MAX || x == INT64_MAX) {
        return INT32_MAX;
    }
    if (x <= 0) {
        ff_record_overflow();
        return INT32_MIN;
    }
#else
    if (x <= 0) {
        ff_record_overflow();
        return ff_convert_q32(-(32LL << 24), 24, out_frac);
    }
#endif
    return ff_convert_q32(ff_log2_internal_q28(x, in_frac), 28, out_frac);
}

/* ln(x) = log2(x) * ln(2) */
FF_INLINE int32_t ff_log_q32(int64_t x, int in_frac, int out_frac) {
#ifdef FF_PROPAGATE_INF
    if (x == INT32_MAX || x == INT64_MAX) {
        return INT32_MAX;
    }
    if (x <= 0) {
        ff_record_overflow();
        return INT32_MIN;
    }
#else
    if (x <= 0) {
        ff_record_overflow();
        return ff_convert_q32(-(32LL << 24), 24, out_frac);
    }
#endif
    int64_t l2 = ff_log2_internal_q28(x, in_frac);
    /* ln(2) in Q30 = 0.6931471805599453 * 2^30 = 744261118 */
    return ff_sat32(ff_mul_q64(l2, 28, 744261118LL, 30, out_frac));
}

/* log10(x) = log2(x) * log10(2) */
FF_INLINE int32_t ff_log10_q32(int64_t x, int in_frac, int out_frac) {
#ifdef FF_PROPAGATE_INF
    if (x == INT32_MAX || x == INT64_MAX) {
        return INT32_MAX;
    }
    if (x <= 0) {
        ff_record_overflow();
        return INT32_MIN;
    }
#else
    if (x <= 0) {
        ff_record_overflow();
        return ff_convert_q32(-(32LL << 24), 24, out_frac);
    }
#endif
    int64_t l2 = ff_log2_internal_q28(x, in_frac);
    /* log10(2) in Q30 = 0.3010299956639812 * 2^30 = 323228497 */
    return ff_sat32(ff_mul_q64(l2, 28, 323228497LL, 30, out_frac));
}

/* 2^x in fixed-point using [-0.5, 0.5] range reduction in Q28/Q30 */
FF_INLINE int32_t ff_exp2_q32(int64_t x, int in_frac, int out_frac) {
#ifdef FF_PROPAGATE_INF
    if (x == INT32_MAX || x == INT64_MAX) {
        return INT32_MAX;
    }
    if (x == INT32_MIN || x == INT64_MIN) {
        return 0;
    }
#endif
    int64_t x28 = ff_rshift_round64(x, in_frac - 28);
    if (x28 >= ((int64_t)31 << 28)) {
        ff_record_overflow();
        return INT32_MAX;
    }
    if (x28 <= -((int64_t)32 << 28)) {
        return 0;
    }
    /* Split x28 = k + f, where k = round(x28), f in [-0.5, 0.5] */
    int64_t k = (x28 >= 0) ? ((x28 + (1LL << 27)) >> 28) : -((-x28 + (1LL << 27)) >> 28);
    int64_t f30 = (x28 - (int64_t)((uint64_t)k << 28)) * 4; /* Q30 in [-2^29, 2^29] */

    /* Degree-7 polynomial for 2^f on [-0.5, 0.5] in Q30 */
    const int64_t e0 = 1073741824LL; /* 1.0 * 2^30 */
    const int64_t e1 =  744261118LL; /* ln(2) * 2^30 */
    const int64_t e2 =  257941248LL; /* ln(2)^2 / 2 * 2^30 */
    const int64_t e3 =   59597083LL; /* ln(2)^3 / 6 * 2^30 */
    const int64_t e4 =   10327387LL; /* ln(2)^4 / 24 * 2^30 */
    const int64_t e5 =    1431680LL; /* ln(2)^5 / 120 * 2^30 */
    const int64_t e6 =     165394LL; /* ln(2)^6 / 720 * 2^30 */
    const int64_t e7 =      16377LL; /* ln(2)^7 / 5040 * 2^30 */

    int64_t p = e7;
    p = e6 + ff_rshift_round64(p * f30, 30);
    p = e5 + ff_rshift_round64(p * f30, 30);
    p = e4 + ff_rshift_round64(p * f30, 30);
    p = e3 + ff_rshift_round64(p * f30, 30);
    p = e2 + ff_rshift_round64(p * f30, 30);
    p = e1 + ff_rshift_round64(p * f30, 30);
    p = e0 + ff_rshift_round64(p * f30, 30);

    /* Result is p * 2^(k - 30) -> want in out_frac */
    int shift = 30 - (int)k - out_frac;
    return ff_sat32(ff_rshift_round64(p, shift));
}

/* e^x = 2^(x * log2(e)) */
FF_INLINE int32_t ff_exp_q32(int64_t x, int in_frac, int out_frac) {
#ifdef FF_PROPAGATE_INF
    if (x == INT32_MAX || x == INT64_MAX) return INT32_MAX;
    if (x == INT32_MIN || x == INT64_MIN) return 0;
#endif
    /* log2(e) in Q30 = 1.4426950408889634 * 2^30 = 1549082005 */
    int64_t scaled = ff_mul_q64(x, in_frac, 1549082005LL, 30, 28);
    return ff_exp2_q32(scaled, 28, out_frac);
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
#ifdef FF_PROPAGATE_INF
    if (base == INT32_MAX || base == INT64_MAX) {
        if (exp == 0) return ff_convert_q32(1, 0, out_frac);
        return (exp > 0) ? INT32_MAX : 0;
    }
    if (exp == INT32_MAX || exp == INT64_MAX || exp == INT32_MIN || exp == INT64_MIN) {
        int64_t l2_chk = ff_log2_internal_q28(base, fb);
        int64_t s = (exp > 0) ? l2_chk : -l2_chk;
        if (s > 0) return INT32_MAX;
        if (s < 0) return 0;
        return ff_convert_q32(1, 0, out_frac);
    }
#endif
    int64_t l2 = ff_log2_internal_q28(base, fb);
    int64_t prod = ff_mul_q64(exp, fe, l2, 28, 28);
    return ff_exp2_q32(prod, 28, out_frac);
}

/* Odd polynomial sin(t) for |t| <= pi/4 in Q30, returns Q30 */
FF_INLINE int64_t ff_sin_poly_q30(int64_t t) {
    int neg = (t < 0);
    int64_t at = neg ? -t : t;
    int64_t t2 = (at * at + (1LL << 29)) >> 30; /* Q30 */
    const int64_t s1 =  1073741824LL; /*  1.0 */
    const int64_t s3 =  -178956971LL; /* -1/6 */
    const int64_t s5 =     8947849LL; /*  1/120 */
    const int64_t s7 =     -213044LL; /* -1/5040 */
    const int64_t s9 =        2959LL; /*  1/362880 */

    int64_t p = s9;
    p = s7 + ff_rshift_round64(p * t2, 30);
    p = s5 + ff_rshift_round64(p * t2, 30);
    p = s3 + ff_rshift_round64(p * t2, 30);
    p = s1 + ff_rshift_round64(p * t2, 30);
    int64_t res = (at * p + (1LL << 29)) >> 30;
    return neg ? -res : res;
}

/* Even polynomial cos(t) for |t| <= pi/4 in Q30, returns Q30 */
FF_INLINE int64_t ff_cos_poly_q30(int64_t t) {
    int64_t at = (t < 0) ? -t : t;
    int64_t t2 = (at * at + (1LL << 29)) >> 30; /* Q30 */
    const int64_t c0  = 1073741824LL; /*  1.0 */
    const int64_t c2  = -536870912LL; /* -1/2 */
    const int64_t c4  =   44739243LL; /*  1/24 */
    const int64_t c6  =   -1491308LL; /* -1/720 */
    const int64_t c8  =      26631LL; /*  1/40320 */
    const int64_t c10 =       -296LL; /* -1/3628800 */

    int64_t p = c10;
    p = c8 + ff_rshift_round64(p * t2, 30);
    p = c6 + ff_rshift_round64(p * t2, 30);
    p = c4 + ff_rshift_round64(p * t2, 30);
    p = c2 + ff_rshift_round64(p * t2, 30);
    p = c0 + ff_rshift_round64(p * t2, 30);
    return p;
}

/* sin(x) in fixed-point: Q30 range reduction + octant folding to [-pi/4, pi/4] */
FF_INLINE int32_t ff_sin_q32(int64_t x, int in_frac, int out_frac) {
    int64_t xr = ff_rshift_round64(x, in_frac - 30);
    const int64_t TWO_PI_Q30 = 6746518852LL;
    const int64_t PI_Q30 = 3373259426LL;
    const int64_t HALF_PI_Q30 = 1686629713LL;
    const int64_t QUARTER_PI_Q30 = 843314857LL;
    const int64_t THREE_QUARTER_PI_Q30 = 2529944570LL;

    xr = xr % TWO_PI_Q30;
    if (xr > PI_Q30) xr -= TWO_PI_Q30;
    if (xr < -PI_Q30) xr += TWO_PI_Q30;

    int sign = 1;
    if (xr < 0) {
        xr = -xr;
        sign = -1;
    }

    int64_t res30;
    if (xr <= QUARTER_PI_Q30) {
        res30 = ff_sin_poly_q30(xr);
    } else if (xr <= THREE_QUARTER_PI_Q30) {
        res30 = ff_cos_poly_q30(HALF_PI_Q30 - xr);
    } else {
        res30 = ff_sin_poly_q30(PI_Q30 - xr);
    }
    res30 *= sign;
    if (res30 > (1LL << 30)) res30 = (1LL << 30);
    if (res30 < -(1LL << 30)) res30 = -(1LL << 30);
    return ff_convert_q32(res30, 30, out_frac);
}

FF_INLINE int32_t ff_cos_q32(int64_t x, int in_frac, int out_frac) {
    int64_t xr = ff_rshift_round64(x, in_frac - 30);
    const int64_t TWO_PI_Q30 = 6746518852LL;
    const int64_t PI_Q30 = 3373259426LL;
    const int64_t HALF_PI_Q30 = 1686629713LL;
    const int64_t QUARTER_PI_Q30 = 843314857LL;
    const int64_t THREE_QUARTER_PI_Q30 = 2529944570LL;

    xr = xr % TWO_PI_Q30;
    if (xr < 0) xr = -xr;
    if (xr > PI_Q30) xr = TWO_PI_Q30 - xr;

    int64_t res30;
    if (xr <= QUARTER_PI_Q30) {
        res30 = ff_cos_poly_q30(xr);
    } else if (xr <= THREE_QUARTER_PI_Q30) {
        res30 = ff_sin_poly_q30(HALF_PI_Q30 - xr);
    } else {
        res30 = -ff_cos_poly_q30(PI_Q30 - xr);
    }
    if (res30 > (1LL << 30)) res30 = (1LL << 30);
    if (res30 < -(1LL << 30)) res30 = -(1LL << 30);
    return ff_convert_q32(res30, 30, out_frac);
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

FF_INLINE int64_t ff_asin_poly_q30(int64_t u30) {
    /* Valid for u30 in [0, 0.5 * 2^30]: asin(u) ~ u*(1 + u^2/6 + 3u^4/40 + 5u^6/112 + 35u^8/1152 + 63u^10/2816) */
    int64_t u2 = (u30 * u30 + (1LL << 29)) >> 30;
    const int64_t a0 = 1073741824LL; /* 1.0 */
    const int64_t a1 =  178956971LL; /* 1/6 */
    const int64_t a2 =   80530637LL; /* 3/40 */
    const int64_t a3 =   47934903LL; /* 5/112 */
    const int64_t a4 =   32622783LL; /* 35/1152 */
    const int64_t a5 =   24022266LL; /* 63/2816 */
    int64_t p = a5;
    p = a4 + ((p * u2 + (1LL << 29)) >> 30);
    p = a3 + ((p * u2 + (1LL << 29)) >> 30);
    p = a2 + ((p * u2 + (1LL << 29)) >> 30);
    p = a1 + ((p * u2 + (1LL << 29)) >> 30);
    p = a0 + ((p * u2 + (1LL << 29)) >> 30);
    return (u30 * p + (1LL << 29)) >> 30;
}

FF_INLINE int32_t ff_asin_q32(int64_t x, int in_frac, int out_frac) {
    int64_t x30 = ff_rshift_round64(x, in_frac - 30);
    const int64_t ONE_30 = 1LL << 30;
    const int64_t HALF_PI_30 = 1686629713LL;
    if (x30 >= ONE_30) return ff_convert_q32(HALF_PI_30, 30, out_frac);
    if (x30 <= -ONE_30) return ff_convert_q32(-HALF_PI_30, 30, out_frac);
    int neg = 0;
    if (x30 < 0) {
        neg = 1;
        x30 = -x30;
    }
    int64_t res30;
    if (x30 <= (1LL << 29)) {
        res30 = ff_asin_poly_q30(x30);
    } else {
        int32_t w30 = ff_sqrt_q32((ONE_30 - x30) >> 1, 30, 30);
        res30 = HALF_PI_30 - (ff_asin_poly_q30(w30) << 1);
    }
    if (neg) res30 = -res30;
    return ff_convert_q32(res30, 30, out_frac);
}

FF_INLINE int32_t ff_acos_q32(int64_t x, int in_frac, int out_frac) {
    const int64_t HALF_PI_30 = 1686629713LL;
    int32_t s30 = ff_asin_q32(x, in_frac, 30);
    return ff_convert_q32(HALF_PI_30 - (int64_t)s30, 30, out_frac);
}

FF_INLINE int64_t ff_atan_unit_q30(int64_t r30) {
    /* r30 in [0, 2^30] -> atan(r) in Q30 */
    const int64_t ONE_30 = 1LL << 30;
    const int64_t TAN_PI_8 = 444757978LL; /* (sqrt(2)-1)*2^30 */
    const int64_t PI_4_30 = 843314857LL;  /* (pi/4)*2^30 */
    int shifted = 0;
    int64_t u = r30;
    if (r30 > TAN_PI_8) {
        shifted = 1;
        /* (r - 1) / (r + 1) in Q30, negative or <= 0 */
        u = ((r30 - ONE_30) << 30) / (r30 + ONE_30);
    }
    int64_t u2 = (u * u + (1LL << 29)) >> 30;
    /* atan(u) = u * (1 - u^2/3 + u^4/5 - u^6/7 + u^8/9 - u^10/11) */
    const int64_t c0 = 1073741824LL;
    const int64_t c1 = -357913941LL;
    const int64_t c2 =  214748365LL;
    const int64_t c3 = -153391689LL;
    const int64_t c4 =  119304647LL;
    const int64_t c5 =  -97612893LL;
    int64_t p = c5;
    p = c4 + ((p * u2 + (1LL << 29)) >> 30);
    p = c3 + ((p * u2 + (1LL << 29)) >> 30);
    p = c2 + ((p * u2 + (1LL << 29)) >> 30);
    p = c1 + ((p * u2 + (1LL << 29)) >> 30);
    p = c0 + ((p * u2 + (1LL << 29)) >> 30);
    int64_t a = (u * p + (1LL << 29)) >> 30;
    return shifted ? (PI_4_30 + a) : a;
}

FF_INLINE int32_t ff_atan2_q32(int64_t y, int fy, int64_t x, int fx, int out_frac) {
    const int64_t PI_30 = 3373259426LL;
    const int64_t HALF_PI_30 = 1686629713LL;
    if (x == 0 && y == 0) return 0;
    if (x == 0) return ff_convert_q32((y > 0) ? HALF_PI_30 : -HALF_PI_30, 30, out_frac);
    if (y == 0) return ff_convert_q32((x > 0) ? 0 : PI_30, 30, out_frac);

    int neg_y = (y < 0);
    int neg_x = (x < 0);
    uint64_t ay = neg_y ? (uint64_t)(-y) : (uint64_t)y;
    uint64_t ax = neg_x ? (uint64_t)(-x) : (uint64_t)x;

    /* Align ax, ay to common frac without losing bits */
    int df = fy - fx;
    if (df > 0) {
        while (df > 0 && ax <= (UINT64_MAX >> 1)) { ax <<= 1; df--; }
        while (df > 0) { ay >>= 1; df--; }
    } else if (df < 0) {
        int ndf = -df;
        while (ndf > 0 && ay <= (UINT64_MAX >> 1)) { ay <<= 1; ndf--; }
        while (ndf > 0) { ax >>= 1; ndf--; }
    }

    int swap = (ay > ax);
    uint64_t num = swap ? ax : ay;
    uint64_t den = swap ? ay : ax;
    if (den == 0) return ff_convert_q32(neg_y ? -HALF_PI_30 : HALF_PI_30, 30, out_frac);
    while (num > (UINT64_MAX >> 30)) {
        num >>= 1;
        den >>= 1;
    }
    int64_t r30 = (den == 0) ? (1LL << 30) : (int64_t)((num << 30) / den);
    int64_t ang = ff_atan_unit_q30(r30);
    if (swap) ang = HALF_PI_30 - ang;
    if (neg_x) ang = PI_30 - ang;
    if (neg_y) ang = -ang;
    return ff_convert_q32(ang, 30, out_frac);
}

FF_INLINE int32_t ff_atan_q32(int64_t x, int in_frac, int out_frac) {
    return ff_atan2_q32(x, in_frac, 1, 0, out_frac);
}

FF_INLINE int32_t ff_floor_q32(int64_t x, int in_frac, int out_frac) {
    if (in_frac <= 0 || in_frac >= 62) {
        return ff_convert_q32(x, in_frac, out_frac);
    }
    int64_t mask = ((int64_t)1 << in_frac) - 1;
    int64_t fl = (x >= 0) ? (x & ~mask) : -((-x + mask) & ~mask);
    return ff_convert_q32(fl, in_frac, out_frac);
}

FF_INLINE int32_t ff_ceil_q32(int64_t x, int in_frac, int out_frac) {
    if (in_frac <= 0 || in_frac >= 62) {
        return ff_convert_q32(x, in_frac, out_frac);
    }
    int64_t mask = ((int64_t)1 << in_frac) - 1;
    int64_t nx = -x;
    int64_t fl = (nx >= 0) ? (nx & ~mask) : -((-nx + mask) & ~mask);
    return ff_convert_q32(-fl, in_frac, out_frac);
}

FF_INLINE int32_t ff_tan_q32(int64_t x, int in_frac, int out_frac) {
    int64_t s = (int64_t)ff_sin_q32(x, in_frac, 30);
    int64_t c = (int64_t)ff_cos_q32(x, in_frac, 30);
    return ff_div_q32(s, 30, c, 30, out_frac);
}

#ifdef __cplusplus
}
#endif

#endif /* FF_MATH_H */
