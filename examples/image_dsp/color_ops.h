#ifndef COLOR_OPS_H
#define COLOR_OPS_H

void rgb_to_luma(const float *r, const float *g, const float *b, float *y, int size);
void gamma_correct(const float *in, float *out, int size, float inv_gamma);
void scale_and_blend(const float *a, const float *b, float *out, float gain, int size);

#endif
