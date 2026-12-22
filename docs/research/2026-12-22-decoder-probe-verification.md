# Decoder floor probe: cross-harness verification

2026-12-22. Verifier: cross-harness pass per `docs/autonomy-policy.md` (claude authored, adversarial review). Scope: `training/decoder_probe.py`, `ops/kaggle/decoder_probe/build/` (not pushed), `docs/research/2026-12-22-decoder-probe-design.md`.

**Verdict: PASS — all six checks pass; the push is not gated by any finding here.** Three caveats are listed at the end; none blocks the push.

## 1. Loss-floor correctness — PASS

The probe question is "smallest decoder mapping Qwen3 codes to ASR-transparent waveform", so the training target must be the stock decoder's output, not the source audio (codes don't preserve source phase; design doc §Loss). Confirmed:

- `build_pairs` encodes each segment with the teacher and immediately decodes the codes back to waveform: `w = teacher.decode(c)` (`training/decoder_probe.py:418`); the source audio is never the target. Stored as int16 pairs (`:420`).
- The loss is multi-resolution STFT + 80-band log-mel + waveform L1 against that teacher waveform (`training/decoder_probe.py:223-241`), matching the design doc.
- Codebook warm start projects the teacher's actual code vectors via one shared top-e SVD basis (`training/decoder_probe.py:182-196`); a shape check (`:190`) fails fast if the checkpoint layout ever changes.
- Independently re-confirmed the design doc's correction against the live checkpoint header (safetensors range read, no download): all 16 decoder quantizer codebooks are `[2048, 256]` (1× `rvq_first` + 15× `rvq_rest`), so `CODEBOOK_SIZES = (2048,)*16` (`training/decoder_probe.py:41`) is correct and the recon's 4096-entry claim was indeed wrong.
- Train/eval disjointness: train = MLS **test** + LibriSpeech train speakers; eval = MLS **dev** + 6 held-out LibriSpeech speakers, split by speaker (`gather_data`, `:594-613`; `split_by_speaker`, `:335-340`). MLS dev/test speakers are disjoint by corpus design.

## 2. Causality — PASS

Mechanical audit plus the existing empirical tests:

- All convolutions are causal: `CausalConv` left-pads by `kernel_size - 1` (`training/decoder_probe.py:75-77`); used for the input conv and every depthwise block conv. No `Conv1d` anywhere else in the student.
- Everything after the depthwise conv in a block is pointwise (LayerNorm over channels, Linear MLP) — no temporal mixing (`:91-94`). The `Upsample` stages are per-step Linears (`:105-108`). No attention, no recurrence, no global normalization over time.
- The iSTFT head is a `ConvTranspose1d` with kernel 960 / stride 240 (`:154`): output sample p depends only on head frames f with `p − 959 ≤ 240f ≤ p`, i.e. frames at or before `p/240` — strictly causal; frame k writes samples only at or after `k*240`, matching the doc.
- Empirical: `test_decoder_is_causal` perturbs codes at frame 20 and asserts output before sample 20·1920 is unchanged and after is not, for xs and s (`training/tests/test_decoder_probe.py:35-46`) — passes.
- Chunked streaming: `chunked_decode` re-runs each chunk with 25 frames of left context and drops exactly `context * 1920` samples (`:170-180`). The head's 3-frame (960−240)/240 tail relative to the last contributing frame is within the 25-frame context, and `test_chunked_decode_matches_full_decode` asserts equality at chunk_size 17 (`:49-56`) — passes. Receptive field is 20 frames (xs) / 25 (s, m) per `receptive_field_frames()` (`:158-168`), matching the stock `chunked_decode` left-context contract of 25.
- Note: the loss's `torch.stft` is centered (`:207`), but the loss touches gradients only — it does not affect the model's streaming property.

## 3. Kernel — PASS

`ops/kaggle/decoder_probe/build/kernel.py` embeds the execution-fix lessons from the training-kernel iterations and matches the `ops/kaggle/es_train/build/kernel.py` conventions:

- Artifacts land under `/kaggle/working`: `probe/report.json`, `probe/decoder-{xs,s,m}.pt`, `probe/samples/`, `bootstrap.log`, `run_summary.json` (header comment, `:19-23`; `main` writes `run_summary.json` under WORKING). Corpus goes to `/kaggle/tmp`, out of the output bundle.
- No cwd-relative traps: all paths absolute (`WORKING`, `SOURCE_DIR`, `DATA_DIR`); the probe subprocess runs with `cwd=SOURCE_DIR` and `PYTHONPATH=SOURCE_DIR`; the probe's own writes are `--out`/`--data` absolute.
- Markers: `mark()` prints `DECODER-PROBE {json}` to stdout and appends to `bootstrap.log` — same pattern as es_train's `ES-KERNEL` markers. The probe's progress lines are tee'd to the log.
- Resume-under-cut: `report.json` is rewritten after **every** condition (including original/teacher before any training) and each checkpoint is `torch.save`d before its conditions are scored (`training/decoder_probe.py:666-674`) — a cut session keeps everything finished. The deadline math splits remaining wall time across sizes and degrades to ≥1 min of training per size (`:659-663`).
- GPU guard: `main` exits early without `nvidia-smi` (machine_shape did not give a GPU) — same as es_train's `check_gpu`.
- 12h cap: `deadline-minutes 125` is far inside any Kaggle GPU session limit; the doc's own estimate is ~2 GPU-hours with a documented +30-40 min CPU-ASR overage contingency.
- Embedded sources verified byte-identical to git HEAD (assemble.py reads `git show HEAD:...`; I compared every embedded `training/decoder_probe.py` and all 15 `ttseval/*` files against the working tree — all MATCH). `training/__init__.py` is embedded as an empty file intentionally (avoids the repo's docstring-only package init depending on nothing).

## 4. Eval path — PASS

- Nothing touches `eval/db`: the probe imports only `ttseval.score.error_rate` and `ttseval.asr.faster_whisper_asr` as libraries and writes only its own `report.json`/checkpoints/samples. Hard rule 1 respected; the report file itself states these are not harness results.
- `FasterWhisperASR.transcribe` takes a numpy PCM array and passes `pcm.astype(np.float32)` directly to `model.transcribe` (`eval/ttseval/asr/faster_whisper_asr.py:43-47`) — no `av.open` on file paths, so the av≥15 breakage that bit `ops/evaluate_es_train.sh:42` (fixed in `056d4bc`) cannot recur. `score_condition` passes float32 numpy arrays (`training/decoder_probe.py:570`).
- GPU ASR runs float16 only after a child-process probe proves CUDA CTranslate2 actually loads (`cuda_asr_works`, `:522-529` — the commit `e585b68` fix), with CPU int8 fallback; the report records which lane ran so results stay interpretable.
- Normalization is the current v4, imported as a library (`from ttseval.score import error_rate`, `:566`) — same code the harness grades with.

## 5. Byte/param math — PASS (one caveat)

Independently recomputed by instantiating the models:

| Preset | params (measured) | fp32 | int4 raw (params/2) | RF frames |
|---|---|---|---|---|
| xs | 3,267,330 | 13.1 MB | 1.63 MB | 20 |
| s | 7,016,130 | 28.1 MB | 3.51 MB | 25 |
| m | 14,113,858 | 56.5 MB | 7.06 MB | 25 |

The design-doc table (3.27M / 7.02M / 14.11M params) matches exactly. Arithmetic checks: embedding table is 32768×32 = 1,048,576 of xs's 3.27M (≈32%), as the doc says; fp32 = params×4; int4 = params/2. xs at int4 (1.63 MB raw) fits the ~3 MB brotli budget for decoder+G2P; s is already over — conclusion holds.

Caveat (not a failure, but a packaging requirement): the 1.63 MB figure assumes **packed 4-bit storage**. I measured a fake-quantized xs stored as fp32 and brotli-11 compressed: 3.30 MB — over budget. So the shipping artifact must actually pack the 4-bit weights; the doc's int4 column is explicitly "raw weight bytes, not measured brotli", so the claim as stated is honest, but anyone budgeting from the fp32-then-compress path would get a surprise.

## 6. Tests — PASS

`flock /tmp/tsc.lock .venv/bin/pytest training/tests/test_decoder_probe.py -q` → **17 passed** in ~4 s (output shape/finiteness, preset band + chunk context, empirical causality xs/s, chunked==full for xs/s, iSTFT basis vs torch irfft, codebook init additivity + wrong-layout rejection, training reduces loss, segment padding, hours cap in build_pairs, fake-quantize isolation, speaker-disjoint split, checkpoint roundtrip). Kernel assemble tests: `pytest ops/kaggle/decoder_probe/tests -q` → **3 passed**.

## Caveats (non-blocking)

1. **Byte budget requires packed int4** (see §5): fp32-storage-plus-brotli of a quantized xs is 3.30 MB, over the ~3 MB budget. The probe itself doesn't claim otherwise; flag for whatever ships the decoder.
2. **scipy arrives transitively** via librosa in the kernel DEPS (`resample` needs `scipy.signal`, `training/decoder_probe.py:260`). It resolves today, but nothing pins it directly; if librosa ever drops scipy from its requirements the kernel fails at resample time. One-line fix if desired.
3. **No CUDA-torch fallback**: unlike es_train's `check_gpu` (installs cu128 torch when the image's torch is CPU), the decoder kernel assumes the image torch has CUDA. Worst case the probe silently trains on CPU and the deadline logic degrades each size to ≥1 min — results would be weak but the run survives and `report.json` records it.

## What I changed

Nothing in the probe, kernel or eval path — no defects found that warranted a fix. This document is the only commit.
