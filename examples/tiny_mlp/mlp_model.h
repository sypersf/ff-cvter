#ifndef MLP_MODEL_H
#define MLP_MODEL_H

#define MLP_DIM 16
#define MLP_HIDDEN 24

typedef struct {
    float w1[MLP_HIDDEN * MLP_DIM];
    float b1[MLP_HIDDEN];
    float w2[MLP_DIM * MLP_HIDDEN];
    float b2[MLP_DIM];
    float gamma[MLP_DIM];
} MlpModel;

void mlp_init(MlpModel *m);
void mlp_infer(const MlpModel *m, const float *input, float *output, int n);

#endif
