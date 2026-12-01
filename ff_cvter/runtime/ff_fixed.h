#ifndef FF_FIXED_H
#define FF_FIXED_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#if defined(__GNUC__) || defined(__clang__)
#define FF_INLINE static inline __attribute__((always_inline))
#elif defined(_MSC_VER)
#define FF_INLINE static __forceinline
#else
#define FF_INLINE static inline
#endif

/* Optional overflow tracking: compile with -DFF_TRACK_OVERFLOW and define g_ff_overflow_count once,
 * or define FF_OVERFLOW_STORAGE in one TU (e.g., ff_bridge.c). */
#ifdef FF_TRACK_OVERFLOW
#ifdef FF_OVERFLOW_STORAGE
volatile uint64_t g_ff_overflow_count = 0;
#else
extern volatile uint64_t g_ff_overflow_count;
#endif
FF_INLINE void ff_record_overflow(void) {
    g_ff_overflow_count++;
}
#else
FF_INLINE void ff_record_overflow(void) {}
#endif

/* Arithmetic shift right with round-half-up: floor(x / 2^shift + 0.5).
 * Handles positive, zero, and negative shift without signed left-shift UB. */
FF_INLINE int64_t ff_rshift_round64(int64_t x, int shift) {
    if (shift == 0) {
        return x;
    }
    if (shift > 0) {
        if (shift >= 63) {
            return (x < 0) ? -1 : 0;
        }
        int64_t half = (int64_t)1 << (shift - 1);
        /* Guard against INT64_MAX + half wraparound */
        if (x > INT64_MAX - half) {
            return (INT64_MAX >> shift);
        }
        return (x + half) >> shift;
    }
    /* shift < 0: left shift by lshift with saturation */
    int lshift = -shift;
    if (lshift >= 63) {
        if (x == 0) {
            return 0;
        }
        ff_record_overflow();
        return (x > 0) ? INT64_MAX : INT64_MIN;
    }
    int64_t max_val = INT64_MAX >> lshift;
    int64_t min_val = INT64_MIN >> lshift;
    if (x > max_val) {
        ff_record_overflow();
        return INT64_MAX;
    }
    if (x < min_val) {
        ff_record_overflow();
        return INT64_MIN;
    }
    return (int64_t)((uint64_t)x << lshift);
}

FF_INLINE int16_t ff_sat16(int64_t x) {
    if (x > INT16_MAX) {
        ff_record_overflow();
        return INT16_MAX;
    }
    if (x < INT16_MIN) {
        ff_record_overflow();
        return INT16_MIN;
    }
    return (int16_t)x;
}

FF_INLINE int32_t ff_sat32(int64_t x) {
    if (x > INT32_MAX) {
        ff_record_overflow();
        return INT32_MAX;
    }
    if (x < INT32_MIN) {
        ff_record_overflow();
        return INT32_MIN;
    }
    return (int32_t)x;
}

FF_INLINE int64_t ff_sat64(int64_t x) {
    return x;
}

#ifdef FF_PROPAGATE_INF
FF_INLINE int ff_inf_sign(int64_t v) {
    if (v == INT32_MAX || v == INT64_MAX) return 1;
    if (v == INT32_MIN || v == INT64_MIN) return -1;
    return 0;
}
#endif

FF_INLINE int ff_isinf_q16(int16_t x) {
    return (x == INT16_MAX || x == INT16_MIN) ? 1 : 0;
}

FF_INLINE int ff_isinf_q32(int32_t x) {
    return (x == INT32_MAX || x == INT32_MIN) ? 1 : 0;
}

FF_INLINE int ff_isinf_q64(int64_t x) {
    return (x == INT64_MAX || x == INT64_MIN) ? 1 : 0;
}

FF_INLINE int16_t ff_convert_q16(int64_t v, int src_frac, int dst_frac) {
    return ff_sat16(ff_rshift_round64(v, src_frac - dst_frac));
}

FF_INLINE int32_t ff_convert_q32(int64_t v, int src_frac, int dst_frac) {
#ifdef FF_PROPAGATE_INF
    int inf_s = ff_inf_sign(v);
    if (inf_s != 0) {
        return (inf_s > 0) ? INT32_MAX : INT32_MIN;
    }
#endif
    return ff_sat32(ff_rshift_round64(v, src_frac - dst_frac));
}

FF_INLINE int64_t ff_convert_q64(int64_t v, int src_frac, int dst_frac) {
#ifdef FF_PROPAGATE_INF
    int inf_s = ff_inf_sign(v);
    if (inf_s != 0) {
        return (inf_s > 0) ? INT64_MAX : INT64_MIN;
    }
#endif
    return ff_rshift_round64(v, src_frac - dst_frac);
}

/* Host/bridge conversion helpers (only for test harness / I/O boundaries) */
FF_INLINE int16_t ff_from_float_q16(double x, int frac) {
    if (x != x) {
        return 0;
    }
    double scale = 1.0;
    if (frac >= 0) {
        for (int i = 0; i < frac; i++) scale *= 2.0;
    } else {
        for (int i = 0; i < -frac; i++) scale *= 0.5;
    }
    double scaled = x * scale;
    /* floor(scaled + 0.5) */
    int64_t q;
    if (scaled >= (double)INT16_MAX) {
        return INT16_MAX;
    }
    if (scaled <= (double)INT16_MIN) {
        return INT16_MIN;
    }
    q = (scaled >= 0.0) ? (int64_t)(scaled + 0.5) : (int64_t)(scaled - 0.5);
    /* Re-adjust negative half-way cases to round-half-up */
    if (scaled < 0.0 && (double)q - scaled > 0.5) {
        q -= 1;
    } else if (scaled < 0.0 && scaled - (double)q >= 0.5) {
        q += 1;
    }
    return ff_sat16(q);
}

FF_INLINE int32_t ff_from_float_q32(double x, int frac) {
    if (x != x) {
        return 0;
    }
    double scale = 1.0;
    if (frac >= 0) {
        for (int i = 0; i < frac; i++) scale *= 2.0;
    } else {
        for (int i = 0; i < -frac; i++) scale *= 0.5;
    }
    double scaled = x * scale;
    if (scaled >= (double)INT32_MAX) {
        return INT32_MAX;
    }
    if (scaled <= (double)INT32_MIN) {
        return INT32_MIN;
    }
    int64_t q = (scaled >= 0.0) ? (int64_t)(scaled + 0.5) : (int64_t)(scaled - 0.5);
    if (scaled < 0.0 && (double)q - scaled > 0.5) {
        q -= 1;
    } else if (scaled < 0.0 && scaled - (double)q >= 0.5) {
        q += 1;
    }
    return ff_sat32(q);
}

FF_INLINE double ff_to_float(int64_t v, int frac) {
    double scale = 1.0;
    if (frac >= 0) {
        for (int i = 0; i < frac; i++) scale *= 0.5;
    } else {
        for (int i = 0; i < -frac; i++) scale *= 2.0;
    }
    return (double)v * scale;
}

/* Arithmetic primitives: inputs in fa, fb; output in f_out */
FF_INLINE int64_t ff_add_q64(int64_t a, int fa, int64_t b, int fb, int f_out) {
#ifdef FF_PROPAGATE_INF
    int sa_inf = ff_inf_sign(a);
    int sb_inf = ff_inf_sign(b);
    if (sa_inf != 0 || sb_inf != 0) {
        int s = (sa_inf != 0) ? sa_inf : sb_inf;
        return (s > 0) ? INT64_MAX : INT64_MIN;
    }
#endif
    int common = (fa > fb) ? fa : fb;
    if (f_out > common) {
        common = f_out;
    }
    int64_t sa = ff_rshift_round64(a, fa - common);
    int64_t sb = ff_rshift_round64(b, fb - common);
    int64_t sum;
    if ((sb > 0 && sa > INT64_MAX - sb)) {
        ff_record_overflow();
        sum = INT64_MAX;
    } else if ((sb < 0 && sa < INT64_MIN - sb)) {
        ff_record_overflow();
        sum = INT64_MIN;
    } else {
        sum = sa + sb;
    }
    return ff_rshift_round64(sum, common - f_out);
}

FF_INLINE int32_t ff_add_q32(int64_t a, int fa, int64_t b, int fb, int f_out) {
#ifdef FF_PROPAGATE_INF
    int sa_inf = ff_inf_sign(a);
    int sb_inf = ff_inf_sign(b);
    if (sa_inf != 0 || sb_inf != 0) {
        int s = (sa_inf != 0) ? sa_inf : sb_inf;
        return (s > 0) ? INT32_MAX : INT32_MIN;
    }
#endif
    int common = (fa > fb) ? fa : fb;
    if (common - fa > 30 || common - fb > 30) {
        common = (fa < fb) ? fa + 15 : fb + 15;
    }
    int64_t sa = ff_rshift_round64(a, fa - common);
    int64_t sb = ff_rshift_round64(b, fb - common);
    return ff_sat32(ff_rshift_round64(sa + sb, common - f_out));
}

FF_INLINE int16_t ff_add_q16(int64_t a, int fa, int64_t b, int fb, int f_out) {
    return ff_sat16(ff_add_q32(a, fa, b, fb, f_out));
}

FF_INLINE int64_t ff_sub_q64(int64_t a, int fa, int64_t b, int fb, int f_out) {
#ifdef FF_PROPAGATE_INF
    int sa_inf = ff_inf_sign(a);
    int sb_inf = ff_inf_sign(b);
    if (sa_inf != 0) return (sa_inf > 0) ? INT64_MAX : INT64_MIN;
    if (sb_inf != 0) return (sb_inf > 0) ? INT64_MIN : INT64_MAX;
#endif
    int common = (fa > fb) ? fa : fb;
    if (f_out > common) {
        common = f_out;
    }
    int64_t sa = ff_rshift_round64(a, fa - common);
    int64_t sb = ff_rshift_round64(b, fb - common);
    int64_t diff;
    if ((sb < 0 && sa > INT64_MAX + sb)) {
        ff_record_overflow();
        diff = INT64_MAX;
    } else if ((sb > 0 && sa < INT64_MIN + sb)) {
        ff_record_overflow();
        diff = INT64_MIN;
    } else {
        diff = sa - sb;
    }
    return ff_rshift_round64(diff, common - f_out);
}

FF_INLINE int32_t ff_sub_q32(int64_t a, int fa, int64_t b, int fb, int f_out) {
#ifdef FF_PROPAGATE_INF
    int sa_inf = ff_inf_sign(a);
    int sb_inf = ff_inf_sign(b);
    if (sa_inf != 0) return (sa_inf > 0) ? INT32_MAX : INT32_MIN;
    if (sb_inf != 0) return (sb_inf > 0) ? INT32_MIN : INT32_MAX;
#endif
    int common = (fa > fb) ? fa : fb;
    if (common - fa > 30 || common - fb > 30) {
        common = (fa < fb) ? fa + 15 : fb + 15;
    }
    int64_t sa = ff_rshift_round64(a, fa - common);
    int64_t sb = ff_rshift_round64(b, fb - common);
    return ff_sat32(ff_rshift_round64(sa - sb, common - f_out));
}

FF_INLINE int16_t ff_sub_q16(int64_t a, int fa, int64_t b, int fb, int f_out) {
    return ff_sat16(ff_sub_q32(a, fa, b, fb, f_out));
}

FF_INLINE int64_t ff_mul_q64(int64_t a, int fa, int64_t b, int fb, int f_out) {
#ifdef FF_PROPAGATE_INF
    if (ff_inf_sign(a) != 0 || ff_inf_sign(b) != 0) {
        if (a == 0 || b == 0) return 0;
        return ((a < 0) ^ (b < 0)) ? INT64_MIN : INT64_MAX;
    }
#endif
#if defined(__SIZEOF_INT128__)
    __int128 prod = (__int128)a * (__int128)b;
    int shift = (fa + fb) - f_out;
    if (shift > 0) {
        if (shift >= 127) {
            return (prod < 0) ? -1 : 0;
        }
        __int128 half = ((__int128)1) << (shift - 1);
        prod = (prod + half) >> shift;
    } else if (shift < 0) {
        int ls = -shift;
        if (ls >= 64) {
            ff_record_overflow();
            return (prod > 0) ? INT64_MAX : (prod < 0 ? INT64_MIN : 0);
        }
        prod <<= ls;
    }
    if (prod > (__int128)INT64_MAX) {
        ff_record_overflow();
        return INT64_MAX;
    }
    if (prod < (__int128)INT64_MIN) {
        ff_record_overflow();
        return INT64_MIN;
    }
    return (int64_t)prod;
#else
    /* Fallback without 128-bit integer: pre-scale to avoid overflow */
    int shift = (fa + fb) - f_out;
    int pre_a = shift / 2;
    int pre_b = shift - pre_a;
    int64_t aa = ff_rshift_round64(a, pre_a);
    int64_t bb = ff_rshift_round64(b, pre_b);
    return aa * bb;
#endif
}

FF_INLINE int32_t ff_mul_q32(int64_t a, int fa, int64_t b, int fb, int f_out) {
#ifdef FF_PROPAGATE_INF
    if (ff_inf_sign(a) != 0 || ff_inf_sign(b) != 0) {
        if (a == 0 || b == 0) return 0;
        return ((a < 0) ^ (b < 0)) ? INT32_MIN : INT32_MAX;
    }
#endif
#if defined(__SIZEOF_INT128__)
    return ff_sat32(ff_mul_q64(a, fa, b, fb, f_out));
#else
    int64_t prod = a * b;
    return ff_sat32(ff_rshift_round64(prod, (fa + fb) - f_out));
#endif
}

FF_INLINE int16_t ff_mul_q16(int64_t a, int fa, int64_t b, int fb, int f_out) {
    int64_t prod = a * b;
    return ff_sat16(ff_rshift_round64(prod, (fa + fb) - f_out));
}

FF_INLINE int64_t ff_div_q64(int64_t a, int fa, int64_t b, int fb, int f_out) {
    if (b == 0) {
        ff_record_overflow();
        return (a >= 0) ? INT64_MAX : INT64_MIN;
    }
    int shift = f_out + fb - fa;
#if defined(__SIZEOF_INT128__)
    __int128 num = (__int128)a;
    __int128 den = (__int128)b;
    if (shift >= 0) {
        num <<= shift;
    } else {
        den <<= (-shift);
    }
    if (den == 0) {
        ff_record_overflow();
        return (num >= 0) ? INT64_MAX : INT64_MIN;
    }
    /* Symmetric half-away-from-zero rounding */
    int neg = ((num < 0) ^ (den < 0));
    unsigned __int128 anum = (num < 0) ? (unsigned __int128)(-num) : (unsigned __int128)num;
    unsigned __int128 aden = (den < 0) ? (unsigned __int128)(-den) : (unsigned __int128)den;
    unsigned __int128 q = (anum + (aden >> 1)) / aden;
    __int128 res = neg ? -(__int128)q : (__int128)q;
    if (res > (__int128)INT64_MAX) {
        ff_record_overflow();
        return INT64_MAX;
    }
    if (res < (__int128)INT64_MIN) {
        ff_record_overflow();
        return INT64_MIN;
    }
    return (int64_t)res;
#else
    int64_t num = ff_rshift_round64(a, -shift);
    return num / b;
#endif
}

FF_INLINE int32_t ff_div_q32(int64_t a, int fa, int64_t b, int fb, int f_out) {
    if (b == 0) {
        ff_record_overflow();
        return (a >= 0) ? INT32_MAX : INT32_MIN;
    }
#ifdef FF_PROPAGATE_INF
    if (ff_inf_sign(a) != 0) {
        return ((a < 0) ^ (b < 0)) ? INT32_MIN : INT32_MAX;
    }
    if (ff_inf_sign(b) != 0) {
        return 0;
    }
#endif
    return ff_sat32(ff_div_q64(a, fa, b, fb, f_out));
}

FF_INLINE int16_t ff_div_q16(int64_t a, int fa, int64_t b, int fb, int f_out) {
    if (b == 0) {
        ff_record_overflow();
        return (a >= 0) ? INT16_MAX : INT16_MIN;
    }
    return ff_sat16(ff_div_q64(a, fa, b, fb, f_out));
}

FF_INLINE int ff_cmp_q(int64_t a, int fa, int64_t b, int fb) {
#if defined(__SIZEOF_INT128__)
    int common = (fa > fb) ? fa : fb;
    __int128 aa = ((__int128)a) << (common - fa);
    __int128 bb = ((__int128)b) << (common - fb);
    if (aa < bb) return -1;
    if (aa > bb) return 1;
    return 0;
#else
    int common = (fa > fb) ? fa : fb;
    int64_t aa = ff_rshift_round64(a, fa - common);
    int64_t bb = ff_rshift_round64(b, fb - common);
    if (aa < bb) return -1;
    if (aa > bb) return 1;
    return 0;
#endif
}

FF_INLINE int16_t ff_neg_q16(int16_t x) {
    if (x == INT16_MIN) {
        ff_record_overflow();
        return INT16_MAX;
    }
    return (int16_t)(-x);
}

FF_INLINE int32_t ff_neg_q32(int32_t x) {
    if (x == INT32_MIN) {
        ff_record_overflow();
        return INT32_MAX;
    }
    return -x;
}

FF_INLINE int64_t ff_neg_q64(int64_t x) {
    if (x == INT64_MIN) {
        ff_record_overflow();
        return INT64_MAX;
    }
    return -x;
}

#ifdef __cplusplus
}
#endif

#endif /* FF_FIXED_H */
