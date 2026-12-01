#include "color_ops.h"
#include <math.h>

void rgb_to_luma(const float *r, const float *g, const float *b, float *y, int size) {
    for (int i = 0; i < size; i++) {
        y[i] = 0.299f * r[i] + 0.587f * g[i] + 0.114f * b[i];
    }
}

void gamma_correct(const float *in, float *out, int size, float inv_gamma) {
    float inv_255 = 1.0f / 255.0f;
    for (int i = 0; i < size; i++) {
        float norm = fminf(fmaxf(in[i] * inv_255, 0.004f), 1.0f);
        out[i] = powf(norm, inv_gamma);
    }
}

void scale_and_blend(const float *a, const float *b, float *out, float gain, int size) {
    float scaled[1024];
    float diff[1024];
    for (int i = 0; i < size; i++) {
        scaled[i] = gain * a[i];
    }
    for (int i = 0; i < size; i++) {
        diff[i] = b[i] - scaled[i];
    }
    for (int i = 0; i < size; i++) {
        out[i] = scaled[i] + diff[i];
    }
}
