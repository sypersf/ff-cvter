#include "fir_filter.h"

void fir_init(FirFilter *f, const float *coeffs, int num_taps) {
    if (num_taps > AUDIO_MAX_TAPS) {
        num_taps = AUDIO_MAX_TAPS;
    }
    f->num_taps = num_taps;
    for (int i = 0; i < num_taps; i++) {
        f->coeffs[i] = coeffs[i];
    }
    for (int i = 0; i < AUDIO_MAX_TAPS + AUDIO_MAX_BLOCK; i++) {
        f->history[i] = 0.0f;
    }
}

void fir_process_block(FirFilter *f, const float *in, float *out, int n) {
    int taps = f->num_taps;
    if (n > AUDIO_MAX_BLOCK) {
        n = AUDIO_MAX_BLOCK;
    }
    for (int i = 0; i < n; i++) {
        f->history[taps - 1 + i] = in[i];
    }
    for (int i = 0; i < n; i++) {
        float acc = 0.0f;
        for (int k = 0; k < taps; k++) {
            acc += f->history[taps - 1 + i - k] * f->coeffs[k];
        }
        out[i] = acc;
    }
    for (int j = 0; j < taps - 1; j++) {
        f->history[j] = f->history[n + j];
    }
}
