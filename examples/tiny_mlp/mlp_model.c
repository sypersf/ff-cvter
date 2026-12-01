#include "mlp_model.h"
#include "nn_layers.h"
#include <math.h>

void mlp_init(MlpModel *m) {
    for (int o = 0; o < MLP_HIDDEN; o++) {
        m->b1[o] = 0.05f * sinf(0.3f * (float)(o + 1));
        for (int i = 0; i < MLP_DIM; i++) {
            float angle = 0.17f * (float)(o + 1) * (float)(i + 1);
            m->w1[o * MLP_DIM + i] = 0.22f * cosf(angle);
        }
    }
    for (int o = 0; o < MLP_DIM; o++) {
        m->b2[o] = 0.04f * cosf(0.4f * (float)(o + 1));
        m->gamma[o] = 0.85f + 0.15f * sinf(0.25f * (float)o);
        for (int i = 0; i < MLP_HIDDEN; i++) {
            float angle = 0.13f * (float)(o + 1) * (float)(i + 1);
            m->w2[o * MLP_HIDDEN + i] = 0.18f * sinf(angle);
        }
    }
}

void mlp_infer(const MlpModel *m, const float *input, float *output, int n) {
    float norm[MLP_DIM];
    float h_raw[MLP_HIDDEN];
    float h_act[MLP_HIDDEN];
    float logits[MLP_DIM];

    nn_rmsnorm(input, m->gamma, norm, n, 1e-4f);
    nn_linear(norm, m->w1, m->b1, h_raw, n, MLP_HIDDEN);
    nn_relu_clamp(h_raw, h_act, MLP_HIDDEN, 0.0f, 3.0f);
    nn_linear(h_act, m->w2, m->b2, logits, MLP_HIDDEN, n);
    nn_residual_axpy(logits, norm, 0.25f, n);
    nn_softmax(logits, output, n);
}
