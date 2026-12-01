#ifndef FFT_RADIX2_H
#define FFT_RADIX2_H

#include "dsp_common.h"

typedef struct {
    int n;
    float tw_re[FFT_SIZE];
    float tw_im[FFT_SIZE];
} FftPlan;

void fft_init(FftPlan *plan, int n);
void fft_forward(const FftPlan *plan, float *re, float *im, int n);
void fft_inverse(const FftPlan *plan, float *re, float *im, int n);

#endif /* FFT_RADIX2_H */
