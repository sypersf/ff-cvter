#include "gain_mix.h"
#include <math.h>

void gain_scale(const float *in, float *out, float gain, int n) {
    for (int i = 0; i < n; i++) {
        out[i] = in[i] * gain;
    }
}

void audio_mix_add(const float *a, const float *b, float *out, int n) {
    for (int i = 0; i < n; i++) {
        out[i] = a[i] + b[i];
    }
}

void audio_mix_axpy(float *out, const float *wet, float wet_gain, int n) {
    for (int i = 0; i < n; i++) {
        out[i] += wet[i] * wet_gain;
    }
}

void audio_soft_limit(const float *in, float *out, float threshold, int n) {
    for (int i = 0; i < n; i++) {
        out[i] = fminf(fmaxf(in[i], -threshold), threshold);
    }
}

float audio_compute_rms_db(const float *in, int n) {
    float sum_sq = 0.0f;
    for (int i = 0; i < n; i++) {
        sum_sq += in[i] * in[i];
    }
    float rms = sqrtf(sum_sq / (float)n);
    float safe_rms = fmaxf(rms, 1e-4f);
    return 20.0f * log10f(safe_rms);
}
