#include "pre_filter.h"

void pre_filter_init(PreFilter *pf) {
    /* 2nd-order Butterworth HPF (~80 Hz @ 48 kHz) to remove DC & subsonic rumble */
    pf->hp_b0 = 0.992622f;
    pf->hp_b1 = -1.985244f;
    pf->hp_b2 = 0.992622f;
    pf->hp_a1 = -1.985190f;
    pf->hp_a2 = 0.985299f;
    pf->z1 = 0.0f;
    pf->z2 = 0.0f;

    /* 15-tap anti-aliasing LPF FIR */
    const float taps[PRE_FIR_TAPS] = {
        0.008f, 0.018f, 0.036f, 0.062f, 0.092f, 0.118f, 0.136f, 0.142f,
        0.136f, 0.118f, 0.092f, 0.062f, 0.036f, 0.018f, 0.008f
    };
    pf->num_taps = PRE_FIR_TAPS;
    for (int i = 0; i < PRE_FIR_TAPS; i++) {
        pf->fir_coeffs[i] = taps[i];
    }
    for (int i = 0; i < PRE_FIR_TAPS + HOP_SIZE; i++) {
        pf->fir_history[i] = 0.0f;
    }
}

void pre_filter_process(PreFilter *pf, const float *in, float *out, int n) {
    float hp_buf[HOP_SIZE];
    if (n > HOP_SIZE) {
        n = HOP_SIZE;
    }
    for (int i = 0; i < n; i++) {
        float x = in[i];
        float y = pf->hp_b0 * x + pf->z1;
        pf->z1 = pf->hp_b1 * x - pf->hp_a1 * y + pf->z2;
        pf->z2 = pf->hp_b2 * x - pf->hp_a2 * y;
        hp_buf[i] = y;
    }

    int taps = pf->num_taps;
    for (int i = 0; i < n; i++) {
        pf->fir_history[taps - 1 + i] = hp_buf[i];
    }
    for (int i = 0; i < n; i++) {
        float acc = 0.0f;
        for (int k = 0; k < taps; k++) {
            acc += pf->fir_history[taps - 1 + i - k] * pf->fir_coeffs[k];
        }
        out[i] = acc;
    }
    for (int j = 0; j < taps - 1; j++) {
        pf->fir_history[j] = pf->fir_history[n + j];
    }
}
