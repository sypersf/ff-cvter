#include "stft_engine.h"
#include <math.h>
#include <stdint.h>
#include <stdio.h>

#define NUM_HOPS 8

int main(void) {
    StftEngine eng;
    stft_engine_init(&eng, 1.5f, 0.45f, 0.85f);

    float in_hop[HOP_SIZE];
    float out_hop[HOP_SIZE];
    float last_db = 0.0f;
    uint32_t rng = 0x9E3779B9u;

    for (int h = 0; h < NUM_HOPS; h++) {
        float amp = (h == 4 || h == 5) ? 1.15f : 0.45f; /* Loud burst in middle hops to trigger DRC */
        for (int i = 0; i < HOP_SIZE; i++) {
            int idx = h * HOP_SIZE + i;
            float t = (float)idx / 48000.0f;
            rng ^= rng << 13;
            rng ^= rng >> 17;
            rng ^= rng << 5;
            float noise = ((float)(int32_t)(rng & 0xFFFF) / 32768.0f - 1.0f) * 0.03f;
            float dc = 0.15f;
            float voice = amp * (0.55f * sinf(2.0f * 3.14159265f * 450.0f * t)
                               + 0.30f * sinf(2.0f * 3.14159265f * 1350.0f * t));
            float hf = 0.25f * sinf(2.0f * 3.14159265f * 11000.0f * t);
            in_hop[i] = dc + voice + hf + noise;
        }
        last_db = stft_engine_process_hop(&eng, in_hop, out_hop, HOP_SIZE);
    }

    printf("stft_last_rms_db=%.4f out[0]=%.6f\n", last_db, out_hop[0]);
    return 0;
}
