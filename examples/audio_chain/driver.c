#include "audio_pipeline.h"
#include <math.h>
#include <stdio.h>

#define BLOCK_LEN 128
#define NUM_BLOCKS 4
#define TAPS 15

int main(void) {
    /* Symmetric windowed-sinc low-pass FIR coefficients (sum ~= 1.0) */
    const float fir_coeffs[TAPS] = {
        0.008f, 0.018f, 0.036f, 0.062f, 0.092f, 0.118f, 0.136f, 0.142f,
        0.136f, 0.118f, 0.092f, 0.062f, 0.036f, 0.018f, 0.008f
    };

    AudioPipeline pipe;
    audio_pipeline_init(&pipe, fir_coeffs, TAPS, 0.35f, 0.65f, 0.90f);

    float in_buf[BLOCK_LEN];
    float out_buf[BLOCK_LEN];
    float last_rms_db = 0.0f;

    for (int blk = 0; blk < NUM_BLOCKS; blk++) {
        for (int i = 0; i < BLOCK_LEN; i++) {
            int idx = blk * BLOCK_LEN + i;
            float t = (float)idx / 48000.0f;
            float s1 = 0.55f * sinf(2.0f * 3.14159265f * 440.0f * t);
            float s2 = 0.30f * sinf(2.0f * 3.14159265f * 2400.0f * t);
            in_buf[i] = s1 + s2;
        }
        last_rms_db = audio_pipeline_process(&pipe, in_buf, out_buf, BLOCK_LEN);
    }

    printf("last_rms_db=%.4f first_out=%.6f\n", last_rms_db, out_buf[0]);
    return 0;
}
