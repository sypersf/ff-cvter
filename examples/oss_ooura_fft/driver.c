#include <stdio.h>
#include <math.h>
#include "fft4g.h"

int main(void) {
    double a[128] = {0}, b[128] = {0}, w[128] = {0};
    int ip[32];

    /* 1. Complex DFT forward + inverse (128 = 64 complex points) */
    ip[0] = 0;
    for (int i = 0; i < 64; i++) {
        double t = (double)i / 64.0;
        a[2 * i]     = 0.5 * cos(2.0 * 3.141592653589793 * 3.0 * t) + 0.25 * sin(2.0 * 3.141592653589793 * 7.0 * t);
        a[2 * i + 1] = 0.3 * sin(2.0 * 3.141592653589793 * 5.0 * t);
    }
    cdft(128, 1, a, ip, w);
    cdft(128, -1, a, ip, w);
    for (int i = 0; i < 128; i++) {
        printf("%.9g\n", a[i] * (1.0 / 64.0));
    }

    /* 2. Real DFT forward + inverse (128 real points) */
    ip[0] = 0;
    for (int i = 0; i < 128; i++) {
        double t = (double)i / 128.0;
        b[i] = 0.6 * sin(2.0 * 3.141592653589793 * 4.0 * t) + 0.2 * cos(2.0 * 3.141592653589793 * 11.0 * t);
    }
    rdft(128, 1, b, ip, w);
    rdft(128, -1, b, ip, w);
    for (int i = 0; i < 128; i++) {
        printf("%.9g\n", b[i] * (2.0 / 128.0));
    }
    return 0;
}
