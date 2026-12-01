#include <stdio.h>
#include <math.h>
#include "celt_lpc.h"
#include "pitch.h"

int main(void) {
    opus_val16 x[64], win[64];
    opus_val32 ac[64];
    for (int i = 0; i < 64; i++) {
        win[i] = 0.5f - 0.5f * cosf(3.14159265f * (float)(i + 1) / 16.0f);
        ac[i] = 0.0f;
    }

    for (int f = 0; f < 6; f++) {
        for (int i = 0; i < 64; i++) {
            float t = (float)(f * 64 + i) / 16000.0f;
            x[i] = 0.6f * sinf(2.0f * 3.14159265f * 220.0f * t)
                 + 0.3f * sinf(2.0f * 3.14159265f * 660.0f * t)
                 + 0.1f * cosf(2.0f * 3.14159265f * 1500.0f * t);
        }
        rnn_autocorr(x, ac, win, 16, 12, 64);
        for (int k = 0; k <= 12; k++) {
            printf("%.9g\n", (double)ac[k]);
        }
    }
    return 0;
}
