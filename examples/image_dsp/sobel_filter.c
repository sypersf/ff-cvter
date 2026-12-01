#include "sobel_filter.h"
#include <math.h>

void gaussian_blur_3x3(const float *in, float *out, int width, int height, int size) {
    (void)size;
    for (int y = 0; y < height; y++) {
        for (int x = 0; x < width; x++) {
            int idx = y * width + x;
            if (y == 0 || y == height - 1 || x == 0 || x == width - 1) {
                out[idx] = in[idx];
            } else {
                int up = (y - 1) * width + x;
                int dn = (y + 1) * width + x;
                float sum =
                    1.0f * in[up - 1] + 2.0f * in[up] + 1.0f * in[up + 1] +
                    2.0f * in[idx - 1] + 4.0f * in[idx] + 2.0f * in[idx + 1] +
                    1.0f * in[dn - 1] + 2.0f * in[dn] + 1.0f * in[dn + 1];
                out[idx] = sum * 0.0625f;
            }
        }
    }
}

void sobel_edges(const float *in, float *mag, float *angle, int width, int height, int size) {
    (void)size;
    for (int y = 0; y < height; y++) {
        for (int x = 0; x < width; x++) {
            int idx = y * width + x;
            if (y == 0 || y == height - 1 || x == 0 || x == width - 1) {
                mag[idx] = 0.0f;
                angle[idx] = 0.0f;
            } else {
                int up = (y - 1) * width + x;
                int dn = (y + 1) * width + x;
                float gx =
                    -in[up - 1] + in[up + 1]
                    - 2.0f * in[idx - 1] + 2.0f * in[idx + 1]
                    - in[dn - 1] + in[dn + 1];
                float gy =
                    -in[up - 1] - 2.0f * in[up] - in[up + 1]
                    + in[dn - 1] + 2.0f * in[dn] + in[dn + 1];
                float g2 = gx * gx + gy * gy;
                if (g2 > 1e-6f) {
                    mag[idx] = sqrtf(g2);
                    float raw_ang = atan2f(gy, gx);
                    float binned = floorf(raw_ang * 1.2732395f + 0.5f) * 0.1f + ceilf(raw_ang * 0.5f) * 0.05f;
                    angle[idx] = raw_ang + 0.02f * binned;
                } else {
                    mag[idx] = 0.0f;
                    angle[idx] = 0.0f;
                }
            }
        }
    }
}
