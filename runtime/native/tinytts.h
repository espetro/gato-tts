/* tiny-tts native C ABI, version 1 (scaffold).
 *
 * Implemented: tinytts_abi_version, tinytts_postprocess_chunk (the pure-C tail
 * of the pipeline, bit-compatible with runtime/web/src/core.mjs postprocess).
 * Declared, not implemented: the runtime handle functions. They return
 * TINYTTS_ERR_UNIMPLEMENTED until a native ONNX backend (or our own kernels)
 * lands. See docs/research/2026-12-22-m1-runtime-slice.md.
 */
#ifndef TINYTTS_H
#define TINYTTS_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define TINYTTS_ABI_VERSION 1
#define TINYTTS_SAMPLE_RATE 24000
#define TINYTTS_GAP_SAMPLES 3600 /* 0.15 s between chunks */

#define TINYTTS_OK 0
#define TINYTTS_ERR_UNIMPLEMENTED (-1)
#define TINYTTS_ERR_ARG (-2)

typedef struct tinytts_runtime tinytts_runtime;

int tinytts_abi_version(void);

/* Trim lead/trail pause frames and apply ~5 ms fades to one model output.
 * wav: n model samples; dur: n_dur int64 frame durations; keep_start != 0
 * keeps the leading pause (first chunk). out must hold n floats.
 * Returns samples written to out, or 0 on bad arguments. */
size_t tinytts_postprocess_chunk(const float *wav, size_t n, const int64_t *dur, size_t n_dur,
                                 int keep_start, float *out);

/* Runtime handle (unimplemented scaffold). */
int tinytts_create(const char *model_path, const char *voice_path, tinytts_runtime **out);
int tinytts_synthesize_chunk(tinytts_runtime *rt, const int64_t *tokens, size_t n_tokens, float speed,
                             float *out, size_t out_cap, size_t *written);
void tinytts_destroy(tinytts_runtime *rt);

#ifdef __cplusplus
}
#endif
#endif
