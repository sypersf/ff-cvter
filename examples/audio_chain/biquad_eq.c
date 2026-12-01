#include "biquad_eq.h"

void biquad_init(BiquadState *s, float b0, float b1, float b2, float a1, float a2) {
    s->b0 = b0;
    s->b1 = b1;
    s->b2 = b2;
    s->a1 = a1;
    s->a2 = a2;
    s->z1 = 0.0f;
    s->z2 = 0.0f;
}

void biquad_process_block(BiquadState *s, const float *in, float *out, int n) {
    for (int i = 0; i < n; i++) {
        float x = in[i];
        float y = s->b0 * x + s->z1;
        s->z1 = s->b1 * x - s->a1 * y + s->z2;
        s->z2 = s->b2 * x - s->a2 * y;
        out[i] = y;
    }
}
