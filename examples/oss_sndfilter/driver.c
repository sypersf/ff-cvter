#include "biquad.h"
#include "compressor.h"
#include <math.h>
#include <stdio.h>

#define CHUNK_SIZE 64
#define NUM_CHUNKS 16

int main(void) {
    sf_biquad_state_st hpf, peak, lpf;
    sf_highpass(&hpf, 48000, 80.0f, 0.707f);
    sf_peaking(&peak, 48000, 1200.0f, 1.2f, 3.0f);
    sf_lowpass(&lpf, 48000, 8000.0f, 0.707f);

    sf_compressor_state_st comp;
    sf_defaultcomp(&comp, 48000);

    sf_sample_st buf_in[CHUNK_SIZE];
    sf_sample_st buf_a[CHUNK_SIZE];
    sf_sample_st buf_b[CHUNK_SIZE];
    sf_sample_st buf_out[CHUNK_SIZE];

    for (int c = 0; c < NUM_CHUNKS; c++) {
        float amp = (c >= 4 && c <= 9) ? 0.85f : 0.25f;
        for (int i = 0; i < CHUNK_SIZE; i++) {
            int idx = c * CHUNK_SIZE + i;
            float t = (float)idx / 48000.0f;
            float sigL = amp * (0.6f * sinf(2.0f * 3.14159265f * 440.0f * t)
                              + 0.25f * sinf(2.0f * 3.14159265f * 3200.0f * t));
            float sigR = amp * (0.5f * cosf(2.0f * 3.14159265f * 550.0f * t)
                              + 0.30f * sinf(2.0f * 3.14159265f * 2600.0f * t));
            buf_in[i] = (sf_sample_st){ sigL + 0.05f, sigR - 0.04f };
        }
        sf_biquad_process(&hpf, CHUNK_SIZE, buf_in, buf_a);
        sf_biquad_process(&peak, CHUNK_SIZE, buf_a, buf_b);
        sf_biquad_process(&lpf, CHUNK_SIZE, buf_b, buf_a);
        sf_compressor_process(&comp, CHUNK_SIZE, buf_a, buf_out);
    }

    printf("oss_sndfilter_out0 L=%.6f R=%.6f\n", buf_out[0].L, buf_out[0].R);
    return 0;
}
