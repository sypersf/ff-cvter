#ifndef FIR_FILTER_H
#define FIR_FILTER_H

#include "audio_common.h"

typedef struct {
    float coeffs[AUDIO_MAX_TAPS];
    float history[AUDIO_MAX_TAPS + AUDIO_MAX_BLOCK];
    int num_taps;
} FirFilter;

void fir_init(FirFilter *f, const float *coeffs, int num_taps);
void fir_process_block(FirFilter *f, const float *in, float *out, int n);

#endif /* FIR_FILTER_H */
