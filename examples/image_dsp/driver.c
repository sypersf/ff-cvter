#include <stdio.h>
#include <math.h>
#include "color_ops.h"
#include "sobel_filter.h"

#define IMG_W 24
#define IMG_H 24
#define IMG_SIZE (IMG_W * IMG_H)

int main(void) {
    float r[IMG_SIZE], g[IMG_SIZE], b[IMG_SIZE];
    float luma[IMG_SIZE], gamma_out[IMG_SIZE], blurred[IMG_SIZE];
    float mag[IMG_SIZE], angle[IMG_SIZE], blended[IMG_SIZE];

    for (int y = 0; y < IMG_H; y++) {
        for (int x = 0; x < IMG_W; x++) {
            int idx = y * IMG_W + x;
            float dx = (float)(x - 12);
            float dy = (float)(y - 12);
            float circle = (dx * dx + dy * dy < 36.0f) ? 180.0f : 35.0f;
            float ramp = 5.0f * (float)x + 3.0f * (float)y;
            r[idx] = 0.6f * circle + 0.4f * ramp;
            g[idx] = 0.5f * circle + 0.5f * (float)(x + y) * 3.0f;
            b[idx] = (x > y) ? (120.0f + 2.0f * (float)y) : (40.0f + 3.0f * (float)x);
        }
    }

    rgb_to_luma(r, g, b, luma, IMG_SIZE);
    gamma_correct(luma, gamma_out, IMG_SIZE, 0.45454545f);
    gaussian_blur_3x3(gamma_out, blurred, IMG_W, IMG_H, IMG_SIZE);
    sobel_edges(blurred, mag, angle, IMG_W, IMG_H, IMG_SIZE);
    scale_and_blend(blurred, mag, blended, 0.6f, IMG_SIZE);

    for (int i = 0; i < IMG_SIZE; i++) {
        printf("%.9g %.9g\n", (double)blended[i], (double)angle[i]);
    }
    return 0;
}
