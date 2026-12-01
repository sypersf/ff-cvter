#ifndef BIQUAD_EQ_H
#define BIQUAD_EQ_H

typedef struct {
    float b0;
    float b1;
    float b2;
    float a1;
    float a2;
    float z1;
    float z2;
} BiquadState;

void biquad_init(BiquadState *s, float b0, float b1, float b2, float a1, float a2);
void biquad_process_block(BiquadState *s, const float *in, float *out, int n);

#endif /* BIQUAD_EQ_H */
