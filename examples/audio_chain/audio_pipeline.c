#include "audio_pipeline.h"

void audio_pipeline_init(
    AudioPipeline *p,
    const float *fir_coeffs,
    int num_taps,
    float dry_gain,
    float wet_gain,
    float limit_thresh
) {
    fir_init(&p->fir, fir_coeffs, num_taps);
    /* Gentle 2nd-order low-shelf / smooth EQ */
    biquad_init(&p->eq, 0.292893f, 0.585786f, 0.292893f, -0.000001f, 0.171573f);
    p->dry_gain = dry_gain;
    p->wet_gain = wet_gain;
    p->limit_thresh = limit_thresh;
}

float audio_pipeline_process(AudioPipeline *p, const float *in, float *out, int n) {
    float stage_fir[AUDIO_MAX_BLOCK];
    float stage_eq[AUDIO_MAX_BLOCK];
    float stage_mix[AUDIO_MAX_BLOCK];

    if (n > AUDIO_MAX_BLOCK) {
        n = AUDIO_MAX_BLOCK;
    }
    fir_process_block(&p->fir, in, stage_fir, n);
    biquad_process_block(&p->eq, stage_fir, stage_eq, n);
    gain_scale(in, stage_mix, p->dry_gain, n);
    audio_mix_axpy(stage_mix, stage_eq, p->wet_gain, n);
    audio_soft_limit(stage_mix, out, p->limit_thresh, n);
    return audio_compute_rms_db(out, n);
}
