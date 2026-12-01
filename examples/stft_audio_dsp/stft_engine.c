#include "stft_engine.h"

void stft_engine_init(StftEngine *eng, float noise_floor, float drc_thresh, float limit_thresh) {
    pre_filter_init(&eng->pre);
    fft_init(&eng->fft, FFT_SIZE);
    spectral_init(&eng->spec, noise_floor, 0.70f);
    post_dynamics_init(&eng->post, drc_thresh, limit_thresh);
    for (int i = 0; i < FFT_SIZE; i++) {
        eng->in_overlap[i] = 0.0f;
    }
    for (int i = 0; i < HOP_SIZE; i++) {
        eng->ola_buf[i] = 0.0f;
    }
}

float stft_engine_process_hop(StftEngine *eng, const float *in_hop, float *out_hop, int n) {
    float pre_out[HOP_SIZE];
    float win_in[FFT_SIZE];
    float re[FFT_SIZE];
    float im[FFT_SIZE];
    float win_out[FFT_SIZE];
    float synth[FFT_SIZE];
    float ola_mix[HOP_SIZE];

    if (n > HOP_SIZE) {
        n = HOP_SIZE;
    }

    /* 1. Pre-filter: DC-blocking Biquad HPF + 15-tap anti-aliasing FIR */
    pre_filter_process(&eng->pre, in_hop, pre_out, n);

    /* 2. Slide overlap buffer by 128 samples and apply sqrt-Hann analysis window */
    for (int i = 0; i < HOP_SIZE; i++) {
        eng->in_overlap[i] = eng->in_overlap[HOP_SIZE + i];
        eng->in_overlap[HOP_SIZE + i] = pre_out[i];
    }
    spectral_apply_window(eng->in_overlap, eng->spec.window, win_in, FFT_SIZE);
    for (int i = 0; i < FFT_SIZE; i++) {
        re[i] = win_in[i];
        im[i] = 0.0f;
    }

    /* 3. 256-pt Radix-2 FFT -> Spectral Wiener Denoiser + EQ -> 256-pt Radix-2 IFFT */
    fft_forward(&eng->fft, re, im, FFT_SIZE);
    spectral_filter_bins(&eng->spec, re, im, FFT_SIZE);
    fft_inverse(&eng->fft, re, im, FFT_SIZE);

    /* 4. Synthesis window + 50% overlap-add */
    for (int i = 0; i < FFT_SIZE; i++) {
        win_out[i] = re[i];
    }
    spectral_apply_window(win_out, eng->spec.window, synth, FFT_SIZE);
    post_ola_add(eng->ola_buf, synth, ola_mix, n);
    for (int i = 0; i < HOP_SIZE; i++) {
        eng->ola_buf[i] = synth[HOP_SIZE + i];
    }

    /* 5. Post-EQ Biquad + Envelope-follower DRC + tanhf soft-clip + safety limiter */
    post_dynamics_process(&eng->post, ola_mix, out_hop, n);

    /* 6. Output frame RMS dB telemetry */
    return post_compute_rms_db(out_hop, n);
}
