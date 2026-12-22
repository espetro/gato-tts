#include "tinytts.h"

#include <math.h>

int tinytts_abi_version(void) { return TINYTTS_ABI_VERSION; }

size_t tinytts_postprocess_chunk(const float *wav, size_t n, const int64_t *dur, size_t n_dur,
                                 int keep_start, float *out) {
  if (!wav || !dur || !out || n == 0 || n_dur == 0) return 0;
  int64_t total = 0;
  for (size_t i = 0; i < n_dur; i++) total += dur[i];
  if (total < 1) total = 1;
  /* Python round(): half to even; nearbyint under the default rounding mode matches. */
  double q = nearbyint((double)n / (double)total);
  int64_t spf = q < 1 ? 1 : (int64_t)q;
  int64_t lead = keep_start ? 0 : (dur[0] - 1 > 0 ? dur[0] - 1 : 0) * spf;
  int64_t trail = (dur[n_dur - 1] - 1 > 0 ? dur[n_dur - 1] - 1 : 0) * spf;
  size_t start = 0, end = n;
  if (lead + trail + spf < (int64_t)n) {
    start = (size_t)lead;
    end = trail ? n - (size_t)trail : n;
  }
  size_t len = end - start;
  for (size_t i = 0; i < len; i++) {
    float v = wav[start + i];
    out[i] = v < -1.0f ? -1.0f : (v > 1.0f ? 1.0f : v);
  }
  size_t f = len / 8 < 120 ? len / 8 : 120;
  for (size_t i = 0; i < f; i++) {
    float g = f == 1 ? 0.0f : (float)((double)i / (double)(f - 1));
    out[i] *= g;
    out[len - 1 - i] *= g;
  }
  return len;
}

int tinytts_create(const char *model_path, const char *voice_path, tinytts_runtime **out) {
  (void)model_path; (void)voice_path;
  if (out) *out = 0;
  return TINYTTS_ERR_UNIMPLEMENTED;
}

int tinytts_synthesize_chunk(tinytts_runtime *rt, const int64_t *tokens, size_t n_tokens, float speed,
                             float *out, size_t out_cap, size_t *written) {
  (void)rt; (void)tokens; (void)n_tokens; (void)speed; (void)out; (void)out_cap;
  if (written) *written = 0;
  return TINYTTS_ERR_UNIMPLEMENTED;
}

void tinytts_destroy(tinytts_runtime *rt) { (void)rt; }
