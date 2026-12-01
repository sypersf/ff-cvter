#ifndef STFT_ENGINE_H
#define STFT_ENGINE_H

#include "dsp_common.h"
#include "pre_filter.h"
#include "fft_radix2.h"
#include "spectral_proc.h"
#include "post_dynamics.h"

typedef struct {
    PreFilter pre;
    FftPlan fft;
    SpectralProc spec;
    PostDynamics post;
    float in_overlap[FFT_SIZE];
    float ola_buf[HOP_SIZE];
} StftEngine;

void stft_engine_init(StftEngine *eng, float noise_floor, float drc_thresh, float limit_thresh);
float stft_engine_process_hop(StftEngine *eng, const float *in_hop, float *out_hop, int n);

#endif /* STFT_ENGINE_H */
