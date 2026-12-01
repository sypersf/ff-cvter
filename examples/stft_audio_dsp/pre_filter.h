#ifndef PRE_FILTER_H
#define PRE_FILTER_H

#include "dsp_common.h"

typedef struct {
    float hp_b0;
    float hp_b1;
    float hp_b2;
    float hp_a1;
    float hp_a2;
    float z1;
    float z2;
    float fir_coeffs[PRE_FIR_TAPS];
    float fir_history[PRE_FIR_TAPS + HOP_SIZE];
    int num_taps;
} PreFilter;

void pre_filter_init(PreFilter *pf);
void pre_filter_process(PreFilter *pf, const float *in, float *out, int n);

#endif /* PRE_FILTER_H */
