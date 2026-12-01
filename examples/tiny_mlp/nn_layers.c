#include "nn_layers.h"
#include <math.h>

void nn_linear(const float *x, const float *W, const float *b, float *y, int in_dim, int out_dim) {
    for (int o = 0; o < out_dim; o++) {
        float acc = b[o];
        int row = o * in_dim;
        for (int i = 0; i < in_dim; i++) {
            acc += W[row + i] * x[i];
        }
        y[o] = acc;
    }
}

void nn_relu_clamp(const float *x, float *y, int n, float lo, float hi) {
    for (int i = 0; i < n; i++) {
        y[i] = fminf(fmaxf(x[i], lo), hi);
    }
}

void nn_residual_axpy(float *y, const float *x, float alpha, int n) {
    for (int i = 0; i < n; i++) {
        y[i] += alpha * x[i];
    }
}

void nn_rmsnorm(const float *x, const float *gamma, float *y, int n, float eps) {
    float sum_sq = 0.0f;
    for (int i = 0; i < n; i++) {
        sum_sq += x[i] * x[i];
    }
    float rms = sqrtf(sum_sq / (float)n + eps);
    float inv_rms = 1.0f / rms;
    for (int i = 0; i < n; i++) {
        y[i] = x[i] * inv_rms * gamma[i];
    }
}

void nn_softmax(const float *logits, float *probs, int n) {
    float max_val = logits[0];
    for (int i = 1; i < n; i++) {
        if (logits[i] > max_val) {
            max_val = logits[i];
        }
    }
    float sum = 0.0f;
    for (int i = 0; i < n; i++) {
        float e = expf(logits[i] - max_val);
        probs[i] = e;
        sum += e;
    }
    float inv_sum = 1.0f / sum;
    for (int i = 0; i < n; i++) {
        probs[i] = probs[i] * inv_sum;
    }
}
