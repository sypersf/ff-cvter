#ifndef GAIN_MIX_H
#define GAIN_MIX_H

void gain_scale(const float *in, float *out, float gain, int n);
void audio_mix_add(const float *a, const float *b, float *out, int n);
void audio_mix_axpy(float *out, const float *wet, float wet_gain, int n);
void audio_soft_limit(const float *in, float *out, float threshold, int n);
float audio_compute_rms_db(const float *in, int n);

#endif /* GAIN_MIX_H */
