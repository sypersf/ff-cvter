#include "post_dynamics.h"
#include <math.h>

void post_dynamics_init(PostDynamics *pd, float thresh, float limit_thresh) {
    /* Gentle 2nd-order smoothing LPF */
    pd->b0 = 0.292893f;
    pd->b1 = 0.585786f;
    pd->b2 = 0.292893f;
    pd->a1 = -0.000001f;
    pd->a2 = 0.171573f;
    pd->z1 = 0.0f;
    pd->z2 = 0.0f;
    pd->env = 0.0f;
    pd->attack = 0.25f;
    pd->release = 0.02f;
    pd->thresh = thresh;
    pd->limit_thresh = limit_thresh;
}

void post_dynamics_process(PostDynamics *pd, const float *in, float *out, int n) {
    float work[HOP_SIZE];
    if (n > HOP_SIZE) {
        n = HOP_SIZE;
    }

    for (int i = 0; i < n; i++) {
        float x = in[i];
        float y = pd->b0 * x + pd->z1;
        pd->z1 = pd->b1 * x - pd->a1 * y + pd->z2;
        pd->z2 = pd->b2 * x - pd->a2 * y;

        float ay = fabsf(y);
        if (ay > pd->env) {
            pd->env = pd->env + pd->attack * (ay - pd->env);
        } else {
            pd->env = pd->env + pd->release * (ay - pd->env);
        }
        float comp_gain = 1.0f;
        if (pd->env > pd->thresh) {
            comp_gain = pd->thresh / pd->env;
        }
        /* Soft saturation + makeup */
        work[i] = tanhf(y * comp_gain * 1.15f);
    }

    float lim = pd->limit_thresh;
    for (int i = 0; i < n; i++) {
        out[i] = fminf(fmaxf(work[i], -lim), lim);
    }
}

void post_ola_add(const float *a, const float *b, float *out, int n) {
    for (int i = 0; i < n; i++) {
        out[i] = a[i] + b[i];
    }
}

float post_compute_rms_db(const float *in, int n) {
    float sum_sq = 0.0f;
    for (int i = 0; i < n; i++) {
        sum_sq += in[i] * in[i];
    }
    float rms = sqrtf(sum_sq / (float)n);
    float safe_rms = fmaxf(rms, 1e-4f);
    return 20.0f * log10f(safe_rms);
}
