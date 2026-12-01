#ifndef NN_LAYERS_H
#define NN_LAYERS_H

void nn_linear(const float *x, const float *W, const float *b, float *y, int in_dim, int out_dim);
void nn_relu_clamp(const float *x, float *y, int n, float lo, float hi);
void nn_residual_axpy(float *y, const float *x, float alpha, int n);
void nn_rmsnorm(const float *x, const float *gamma, float *y, int n, float eps);
void nn_softmax(const float *logits, float *probs, int n);

#endif
