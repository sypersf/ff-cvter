#include "fft_radix2.h"
#include <math.h>

void fft_init(FftPlan *plan, int n) {
    if (n > FFT_SIZE) {
        n = FFT_SIZE;
    }
    plan->n = n;
    for (int i = 0; i < FFT_SIZE; i++) {
        plan->tw_re[i] = 1.0f;
        plan->tw_im[i] = 0.0f;
    }
    for (int half = 1; half < n; half <<= 1) {
        for (int k = 0; k < half; k++) {
            float angle = -3.14159265358979323846f * (float)k / (float)half;
            plan->tw_re[half + k] = cosf(angle);
            plan->tw_im[half + k] = sinf(angle);
        }
    }
}

void fft_forward(const FftPlan *plan, float *re, float *im, int n) {
    /* In-place bit-reversal permutation */
    int j = 0;
    for (int i = 1; i < n; i++) {
        int bit = n >> 1;
        while (j & bit) {
            j ^= bit;
            bit >>= 1;
        }
        j ^= bit;
        if (i < j) {
            float tr = re[i];
            re[i] = re[j];
            re[j] = tr;
            float ti = im[i];
            im[i] = im[j];
            im[j] = ti;
        }
    }

    /* Iterative Cooley-Tukey Radix-2 butterfly stages */
    for (int half = 1; half < n; half <<= 1) {
        int step = half << 1;
        for (int i = 0; i < n; i += step) {
            for (int k = 0; k < half; k++) {
                float wr = plan->tw_re[half + k];
                float wi = plan->tw_im[half + k];
                float r1 = re[i + k];
                float i1 = im[i + k];
                float r2 = re[i + half + k];
                float i2 = im[i + half + k];
                float tr = wr * r2 - wi * i2;
                float ti = wr * i2 + wi * r2;
                re[i + k] = r1 + tr;
                im[i + k] = i1 + ti;
                re[i + half + k] = r1 - tr;
                im[i + half + k] = i1 - ti;
            }
        }
    }
}

void fft_inverse(const FftPlan *plan, float *re, float *im, int n) {
    float neg_one = -1.0f;
    for (int i = 0; i < n; i++) {
        im[i] = im[i] * neg_one;
    }
    fft_forward(plan, re, im, n);
    float inv_n = 1.0f / (float)n;
    float neg_inv_n = -inv_n;
    for (int i = 0; i < n; i++) {
        re[i] = re[i] * inv_n;
    }
    for (int i = 0; i < n; i++) {
        im[i] = im[i] * neg_inv_n;
    }
}
