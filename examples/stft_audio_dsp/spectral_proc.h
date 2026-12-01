#ifndef SPECTRAL_PROC_H
#define SPECTRAL_PROC_H

#include "dsp_common.h"

typedef struct {
    float window[FFT_SIZE];
    float eq_curve[NUM_BINS];
    float prev_gain[NUM_BINS];
    float noise_floor;
    float smooth_alpha;
} SpectralProc;

void spectral_init(SpectralProc *sp, float noise_floor, float smooth_alpha);
void spectral_apply_window(const float *in, const float *win, float *out, int n);
void spectral_filter_bins(SpectralProc *sp, float *re, float *im, int n);

#endif /* SPECTRAL_PROC_H */
