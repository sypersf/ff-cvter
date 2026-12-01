#ifndef AUDIO_PIPELINE_H
#define AUDIO_PIPELINE_H

#include "audio_common.h"
#include "fir_filter.h"
#include "biquad_eq.h"
#include "gain_mix.h"

typedef struct {
    FirFilter fir;
    BiquadState eq;
    float wet_gain;
    float dry_gain;
    float limit_thresh;
} AudioPipeline;

void audio_pipeline_init(
    AudioPipeline *p,
    const float *fir_coeffs,
    int num_taps,
    float dry_gain,
    float wet_gain,
    float limit_thresh
);

float audio_pipeline_process(AudioPipeline *p, const float *in, float *out, int n);

#endif /* AUDIO_PIPELINE_H */
