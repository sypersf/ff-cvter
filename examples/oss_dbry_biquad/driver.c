#include <stdio.h>
#include <math.h>
#include "biquad.h"

int main(void) {
    BiquadCoefficients lp, hp;
    Biquad f1, f2;
    biquad_lowpass(&lp, 0.12);
    biquad_highpass(&hp, 0.02);
    biquad_init(&f1, &lp, 1.0);
    biquad_init(&f2, &hp, 1.0);

    artsample_t buf[256];
    for (int i = 0; i < 256; i++) {
        double t = (double)i / 48000.0;
        buf[i] = (artsample_t)(0.5 * sin(2.0 * 3.14159265 * 440.0 * t)
                             + 0.3 * sin(2.0 * 3.14159265 * 9000.0 * t));
    }
    biquad_apply_buffer(&f1, buf, 256, 1);
    biquad_apply_buffer(&f2, buf, 256, 1);

    for (int i = 0; i < 256; i++) {
        artsample_t s = biquad_apply_sample(&f1, buf[i]);
        printf("%.9g\n", (double)s);
    }
    return 0;
}
