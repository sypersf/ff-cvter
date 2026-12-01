#ifndef POST_DYNAMICS_H
#define POST_DYNAMICS_H

#include "dsp_common.h"

typedef struct {
    float b0;
    float b1;
    float b2;
    float a1;
    float a2;
    float z1;
    float z2;
    float env;
    float attack;
    float release;
    float thresh;
    float limit_thresh;
} PostDynamics;

void post_dynamics_init(PostDynamics *pd, float thresh, float limit_thresh);
void post_dynamics_process(PostDynamics *pd, const float *in, float *out, int n);
void post_ola_add(const float *a, const float *b, float *out, int n);
float post_compute_rms_db(const float *in, int n);

#endif /* POST_DYNAMICS_H */
