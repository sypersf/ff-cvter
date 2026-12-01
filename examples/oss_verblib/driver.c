#include <stdio.h>
#include <math.h>
#include "verblib.h"

int main(void) {
    verblib verb;
    verblib_initialize(&verb, 44100, 1);
    verblib_set_room_size(&verb, 0.75f);
    verblib_set_damping(&verb, 0.4f);
    verblib_set_wet(&verb, 0.6f);
    verblib_set_dry(&verb, 0.4f);

    float in[64], out[64];
    for (int b = 0; b < 12; b++) {
        for (int i = 0; i < 64; i++) {
            float t = (float)(b * 64 + i) / 44100.0f;
            in[i] = 0.4f * sinf(2.0f * 3.14159265f * 440.0f * t)
                  + 0.25f * cosf(2.0f * 3.14159265f * 1320.0f * t);
        }
        verblib_process(&verb, in, out, 64);
        for (int i = 0; i < 64; i++) {
            printf("%.9g\n", (double)out[i]);
        }
    }
    return 0;
}
