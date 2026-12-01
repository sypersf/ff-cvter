#ifndef FF_SIMD_H
#define FF_SIMD_H

#include "ff_simd_scalar.h"

#if defined(FF_BACKEND_SCALAR)
  #define FF_SIMD_ACTIVE_BACKEND "scalar"
  #define ff_simd_dot_q16      ff_simd_dot_q16_scalar
  #define ff_simd_dot_q32      ff_simd_dot_q32_scalar
  #define ff_simd_dot_rev_q16          ff_simd_dot_rev_q16_scalar
  #define ff_simd_dot_rev_q32          ff_simd_dot_rev_q32_scalar
  #define ff_simd_dot_scaled_q32       ff_simd_dot_scaled_q32_scalar
  #define ff_simd_dot_rev_scaled_q32   ff_simd_dot_rev_scaled_q32_scalar
  #define ff_simd_vscale_q16   ff_simd_vscale_q16_scalar
  #define ff_simd_vscale_q32   ff_simd_vscale_q32_scalar
  #define ff_simd_vadd_q16     ff_simd_vadd_q16_scalar
  #define ff_simd_vadd_q32     ff_simd_vadd_q32_scalar
  #define ff_simd_vsub_q16     ff_simd_vsub_q16_scalar
  #define ff_simd_vsub_q32     ff_simd_vsub_q32_scalar
  #define ff_simd_vmul_q16     ff_simd_vmul_q16_scalar
  #define ff_simd_vmul_q32     ff_simd_vmul_q32_scalar
  #define ff_simd_vaxpy_q16    ff_simd_vaxpy_q16_scalar
  #define ff_simd_vaxpy_q32    ff_simd_vaxpy_q32_scalar
  #define ff_simd_vclamp_q16   ff_simd_vclamp_q16_scalar
  #define ff_simd_vclamp_q32   ff_simd_vclamp_q32_scalar
  #define ff_simd_butterfly_q32       ff_simd_butterfly_q32_scalar
  #define ff_simd_butterfly_q32_tw16  ff_simd_butterfly_q32_tw16_scalar

#elif defined(FF_BACKEND_NEON) || (!defined(FF_BACKEND_AVX2) && (defined(__ARM_NEON) || defined(__aarch64__)))
  #include "ff_simd_neon.h"
  #define FF_SIMD_ACTIVE_BACKEND "neon"
  #define ff_simd_dot_q16      ff_simd_dot_q16_neon
  #define ff_simd_dot_q32      ff_simd_dot_q32_neon
  #define ff_simd_dot_rev_q16          ff_simd_dot_rev_q16_neon
  #define ff_simd_dot_rev_q32          ff_simd_dot_rev_q32_neon
  #define ff_simd_dot_scaled_q32       ff_simd_dot_scaled_q32_neon
  #define ff_simd_dot_rev_scaled_q32   ff_simd_dot_rev_scaled_q32_neon
  #define ff_simd_vscale_q16   ff_simd_vscale_q16_neon
  #define ff_simd_vscale_q32   ff_simd_vscale_q32_neon
  #define ff_simd_vadd_q16     ff_simd_vadd_q16_neon
  #define ff_simd_vadd_q32     ff_simd_vadd_q32_neon
  #define ff_simd_vsub_q16     ff_simd_vsub_q16_neon
  #define ff_simd_vsub_q32     ff_simd_vsub_q32_neon
  #define ff_simd_vmul_q16     ff_simd_vmul_q16_neon
  #define ff_simd_vmul_q32     ff_simd_vmul_q32_neon
  #define ff_simd_vaxpy_q16    ff_simd_vaxpy_q16_neon
  #define ff_simd_vaxpy_q32    ff_simd_vaxpy_q32_neon
  #define ff_simd_vclamp_q16   ff_simd_vclamp_q16_neon
  #define ff_simd_vclamp_q32   ff_simd_vclamp_q32_neon
  #define ff_simd_butterfly_q32       ff_simd_butterfly_q32_neon
  #define ff_simd_butterfly_q32_tw16  ff_simd_butterfly_q32_tw16_neon

#elif defined(FF_BACKEND_AVX2) || defined(__AVX2__)
  #include "ff_simd_avx2.h"
  #define FF_SIMD_ACTIVE_BACKEND "avx2"
  #define ff_simd_dot_q16      ff_simd_dot_q16_avx2
  #define ff_simd_dot_q32      ff_simd_dot_q32_avx2
  #define ff_simd_dot_rev_q16          ff_simd_dot_rev_q16_avx2
  #define ff_simd_dot_rev_q32          ff_simd_dot_rev_q32_avx2
  #define ff_simd_dot_scaled_q32       ff_simd_dot_scaled_q32_avx2
  #define ff_simd_dot_rev_scaled_q32   ff_simd_dot_rev_scaled_q32_avx2
  #define ff_simd_vscale_q16   ff_simd_vscale_q16_avx2
  #define ff_simd_vscale_q32   ff_simd_vscale_q32_avx2
  #define ff_simd_vadd_q16     ff_simd_vadd_q16_avx2
  #define ff_simd_vadd_q32     ff_simd_vadd_q32_avx2
  #define ff_simd_vsub_q16     ff_simd_vsub_q16_avx2
  #define ff_simd_vsub_q32     ff_simd_vsub_q32_avx2
  #define ff_simd_vmul_q16     ff_simd_vmul_q16_avx2
  #define ff_simd_vmul_q32     ff_simd_vmul_q32_avx2
  #define ff_simd_vaxpy_q16    ff_simd_vaxpy_q16_avx2
  #define ff_simd_vaxpy_q32    ff_simd_vaxpy_q32_avx2
  #define ff_simd_vclamp_q16   ff_simd_vclamp_q16_avx2
  #define ff_simd_vclamp_q32   ff_simd_vclamp_q32_avx2
  #define ff_simd_butterfly_q32       ff_simd_butterfly_q32_avx2
  #define ff_simd_butterfly_q32_tw16  ff_simd_butterfly_q32_tw16_avx2

#else
  #define FF_SIMD_ACTIVE_BACKEND "scalar"
  #define ff_simd_dot_q16      ff_simd_dot_q16_scalar
  #define ff_simd_dot_q32      ff_simd_dot_q32_scalar
  #define ff_simd_dot_rev_q16          ff_simd_dot_rev_q16_scalar
  #define ff_simd_dot_rev_q32          ff_simd_dot_rev_q32_scalar
  #define ff_simd_dot_scaled_q32       ff_simd_dot_scaled_q32_scalar
  #define ff_simd_dot_rev_scaled_q32   ff_simd_dot_rev_scaled_q32_scalar
  #define ff_simd_vscale_q16   ff_simd_vscale_q16_scalar
  #define ff_simd_vscale_q32   ff_simd_vscale_q32_scalar
  #define ff_simd_vadd_q16     ff_simd_vadd_q16_scalar
  #define ff_simd_vadd_q32     ff_simd_vadd_q32_scalar
  #define ff_simd_vsub_q16     ff_simd_vsub_q16_scalar
  #define ff_simd_vsub_q32     ff_simd_vsub_q32_scalar
  #define ff_simd_vmul_q16     ff_simd_vmul_q16_scalar
  #define ff_simd_vmul_q32     ff_simd_vmul_q32_scalar
  #define ff_simd_vaxpy_q16    ff_simd_vaxpy_q16_scalar
  #define ff_simd_vaxpy_q32    ff_simd_vaxpy_q32_scalar
  #define ff_simd_vclamp_q16   ff_simd_vclamp_q16_scalar
  #define ff_simd_vclamp_q32   ff_simd_vclamp_q32_scalar
  #define ff_simd_butterfly_q32       ff_simd_butterfly_q32_scalar
  #define ff_simd_butterfly_q32_tw16  ff_simd_butterfly_q32_tw16_scalar
#endif

#endif /* FF_SIMD_H */
