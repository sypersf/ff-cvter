#include "spectral_proc.h"
#include <math.h>

void spectral_init(SpectralProc *sp, float noise_floor, float smooth_alpha) {
    sp->noise_floor = noise_floor;
    sp->smooth_alpha = smooth_alpha;

    /* sqrt-Hann window so analysis * synthesis = Hann (50% COLA perfect reconstruction) */
    for (int i = 0; i < FFT_SIZE; i++) {
        float hann = 0.5f * (1.0f - cosf(2.0f * 3.14159265358979323846f * (float)i / (float)FFT_SIZE));
        sp->window[i] = sqrtf(hann);
    }

    /* Spectral EQ curve: gentle voice presence boost, strong HF noise rolloff */
    for (int k = 0; k < NUM_BINS; k++) {
        float norm_f = (float)k / (float)(NUM_BINS - 1);
        float eq = 1.0f;
        if (norm_f < 0.02f) {
            eq = 0.25f + 37.5f * norm_f;
        } else if (norm_f < 0.25f) {
            eq = 1.15f;
        } else {
            float decay = (norm_f - 0.25f) * 2.2f;
            eq = fmaxf(0.15f, 1.15f - decay);
        }
        sp->eq_curve[k] = eq;
        sp->prev_gain[k] = eq;
    }
}

void spectral_apply_window(const float *in, const float *win, float *out, int n) {
    for (int i = 0; i < n; i++) {
        out[i] = in[i] * win[i];
    }
}

void spectral_filter_bins(SpectralProc *sp, float *re, float *im, int n) {
    float bin_gain[FFT_SIZE];
    int half = n / 2;
    float one_minus_alpha = 1.0f - sp->smooth_alpha;

    for (int k = 0; k <= half; k++) {
        float mag = sqrtf(re[k] * re[k] + im[k] * im[k] + 1e-4f);
        float wiener = mag / (mag + sp->noise_floor);
        float target_g = wiener * sp->eq_curve[k];
        float g = sp->smooth_alpha * sp->prev_gain[k] + one_minus_alpha * target_g;
        sp->prev_gain[k] = g;
        bin_gain[k] = g;
        if (k > 0 && k < half) {
            bin_gain[n - k] = g;
        }
    }

    for (int k = 0; k < n; k++) {
        re[k] = re[k] * bin_gain[k];
    }
    for (int k = 0; k < n; k++) {
        im[k] = im[k] * bin_gain[k];
    }
}
