#include <stdio.h>
#include <math.h>
#include "mlp_model.h"

int main(void) {
    MlpModel model;
    mlp_init(&model);

    float x[MLP_DIM];
    float probs[MLP_DIM];
    for (int sample = 0; sample < 24; sample++) {
        for (int i = 0; i < MLP_DIM; i++) {
            float phase = 0.19f * (float)(sample + 1) + 0.31f * (float)i;
            x[i] = 0.65f * sinf(phase) + 0.25f * cosf(2.0f * phase);
        }
        mlp_infer(&model, x, probs, MLP_DIM);
        for (int i = 0; i < MLP_DIM; i++) {
            printf("%.9g\n", (double)probs[i]);
        }
    }
    return 0;
}
