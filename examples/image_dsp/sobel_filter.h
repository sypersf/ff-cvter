#ifndef SOBEL_FILTER_H
#define SOBEL_FILTER_H

void gaussian_blur_3x3(const float *in, float *out, int width, int height, int size);
void sobel_edges(const float *in, float *mag, float *angle, int width, int height, int size);

#endif
