# Decoder floor probe: design

2026-12-22. Question: what is the smallest decoder that maps Qwen3-TTS-Tokenizer-12Hz codes to ASR-transparent waveform? Context: `2026-12-22-qwen3-tts-tokenizer-recon.md` (the stock decoder is 114.3M params, 6-29x over budget). Code: `training/decoder_probe.py`. Kernel: `ops/kaggle/decoder_probe/build/`, not pushed.

No results yet. Everything numeric below is either counted from the model or an estimate, and says which.

## Correction to the recon

All 16 codebooks in the released checkpoint have 2048 entries, including the semantic one. `config.json` says `semantic_codebook_size: 4096`, but the modeling code never passes it to the quantizer, which is built with `bins=codebook_size`; the loaded tensor is `[2048, 256]`. The recon's "4096-entry semantic quantizer" is wrong. A frame is 16 x 11 = 176 bits, which leaves the ~2.2 kbps figure as it was.

## Architecture

Codes `[B, 16, T]` at 12.5 Hz to 24 kHz waveform `[B, T * 1920]`:

1. One embedding table per codebook (32768 rows), the 16 rows summed per frame. Additive like the teacher's residual VQ. Warm-started by projecting the teacher's code vectors onto one shared top-e SVD basis.
2. Causal conv (kernel 3), then causal ConvNeXt blocks at 12.5 Hz (depthwise kernel 5), 2x sub-pixel upsample, blocks at 25 Hz (kernel 7), 4x upsample, blocks at 100 Hz (kernel 7).
3. Head predicting log magnitude and phase for a 960-point iSTFT at hop 240, implemented as one `ConvTranspose1d` with a fixed windowed-irfft kernel. The kernel is a buffer, rebuilt at load, not shipped weight.

No attention and no recurrence. Frame k of the head only writes samples at or after k * 240, so there is no lookahead at all, and the receptive field is 20-25 code frames. That keeps it within the stock `chunked_decode` left context of 25 frames: chunked output equals full output (tested, `atol=1e-5`). Ops are Gather, Conv, ConvTranspose, LayerNorm, MatMul, GELU, Exp, Cos, Sin; ONNX export of the student has not been tried.

| Preset | embed | width | blocks (12.5/25/100 Hz) | params | fp32 | int4 (params / 2) | RF frames | CPU RTF, 1 thread, M-series |
|---|---|---|---|---|---|---|---|---|
| xs | 32 | 192 | 2/2/4 | 3.27M | 13.1 MB | 1.6 MB | 20 | ~0.001-0.003 |
| s | 48 | 256 | 2/3/7 | 7.02M | 28.1 MB | 3.5 MB | 25 | ~0.002-0.005 |
| m | 64 | 384 | 2/3/7 | 14.11M | 56.4 MB | 7.1 MB | 25 | ~0.008 |

Byte budget, stated plainly: the headroom for codec decoder plus G2P is ~3 MB brotli. Only `xs` at int4 (1.6 MB raw) fits it with room for G2P. `s` at int4 is already over, and `m` is there to locate the quality curve, not to ship. If `xs` fails and `s` passes, the next question is a cheaper embedding (factorized codebooks: the table is 1.0M of `xs`'s 3.3M) and ternary or lower-bit weights. The int4 column is raw weight bytes, not measured brotli.

## Loss

Multi-resolution STFT (256, 512, 1024, 2048; spectral convergence plus log-magnitude L1), 80-band log-mel L1, waveform L1, weights 1:1:1. No adversarial term (out of scope). Target is the teacher's decode of the codes, not the source audio: the codes do not preserve the source phase (9.5 dB SNR in the recon), so the source is not a reachable target.

AdamW, lr 1e-3, betas (0.8, 0.99), cosine to 5% over whichever of the time or step budget ends first, batch 16 of 5.12 s segments, fp32.

## Data

| Split | Source | Notes |
|---|---|---|
| train | MLS **test** split es/fr/de, 12 speaker archives each, plus LibriSpeech dev-clean (34 of 40 speakers) | interleaved by language, capped at 6 h of segments and 20 min of teacher encoding |
| eval | MLS **dev** split es/fr/de (8 speaker archives each) plus the 6 held-out LibriSpeech speakers | 30 clips per language, 120 total, 3-15 s |

The task suggested the harvested es/fr/de shards. They are 320 clips each, have no English, and are not in the kernel; the official MLS mirror on Hugging Face (`facebook/multilingual_librispeech`, revision `2e83e618`) serves per-speaker FLAC archives, so the kernel fetches a few hundred MB instead of 14-29 GB tarballs. Both sources are CC-BY-4.0 and already in the provenance register (MLS, LibriSpeech rows). A shipped decoder trained on them carries attribution. Note the MLS use here is new relative to the register row (test/dev splits, via the HF mirror, for codec distillation); add that to the row if the decoder goes forward. MLS dev and test speakers are disjoint from each other by corpus design.

The local es/fr/de shards remain useful as a second held-out check on a harvested checkpoint:

```bash
# in an isolated venv with qwen-tts==0.1.1, transformers==4.57.3, faster-whisper, jiwer, scipy
PYTHONPATH=eval:. python -m training.decoder_probe --checkpoint decoder-xs.pt --out report-local.json \
  --eval-manifest es=ops/kaggle/shard_kernel/out-es-v2/shard/shard_manifest.jsonl \
  --eval-manifest fr=ops/kaggle/shard_kernel/out-fr/shard/shard_manifest.jsonl \
  --eval-manifest de=ops/kaggle/shard_kernel/out-de/shard/shard_manifest.jsonl
```

Those shards are MLS train clips, so they are disjoint from this probe's training data.

## Evaluation

ASR round trip with faster-whisper-small and `ttseval` normalization v4, imported as a library; nothing is written to `eval/db`, so none of these numbers are harness results (hard rule 1). Conditions on the same 120 clips: original, teacher, then each student and its int4 fake-quantized copy (weight-only, symmetric, per output row). The report also carries params, byte sizes and single-thread decode RTF on the Kaggle CPU.

The bar, fixed before seeing results: a student is **ASR-transparent** if its mean WER is within 0.02 absolute of the teacher's on these clips, overall, and within 0.04 in every language. The recon's 0.1045 ceiling was measured on piper English audio and normalization v3, so it is not comparable; the teacher condition in this run is the ceiling.

On GPU the ASR runs float16, not the harness lane's CPU int8. It falls back to CPU int8 if CUDA does not load. `report.json` records which one ran; all conditions in a run share it.

## Cost estimate

Estimates, not measurements: T4 training and teacher throughput have not been observed.

| Phase | Minutes |
|---|---|
| pip install, teacher and ASR download | ~3 |
| corpus download and extract | ~5 |
| teacher encode/decode of eval clips and up to 6 h of audio | 5-20 (capped at 20 for training audio) |
| training, 3 sizes x up to 28 | ~84 |
| ASR over 8 conditions x 120 clips on GPU | ~10 |

About 2 GPU-hours, one T4 session. The run has a 125 min deadline after which remaining sizes get shorter training, never less than 1 min each; it is a soft limit (with CPU ASR expect roughly 30-40 min over). `report.json` is rewritten after every condition and each checkpoint is saved before scoring, so a cut session keeps what finished. Sizes train smallest first.

Verified locally on CPU with the real teacher and ASR (1 archive per language, 3-4 steps): download, encode, decode, codebook warm start, training, checkpoint, int4, WER, RTF. Not verified: anything CUDA, the kernel's pip resolution on the Kaggle image, and throughput.

## What this probe answers

- Whether any of 3.3M, 7M or 14M params reaches the teacher's round-trip WER after about half a GPU-hour of reconstruction-only training, on es/fr/de/en.
- How WER moves with size, and what int4 costs without quantization-aware training.
- CPU decode cost of this shape.

## What it does not answer

- **A floor in the strict sense.** A failure at this training length is an upper bound on quality, not proof the size cannot work. Check whether loss was still falling (`train.history`) before concluding.
- **Listening quality.** ASR accepts buzzy, phasey audio. Without an adversarial loss expect exactly that; listen to `probe/samples/`. A WER pass is necessary, not sufficient.
- **Bandwidth above 8 kHz.** Every corpus here is 16 kHz audio upsampled to 24 kHz, so the student never sees high-band targets. A shipping decoder needs 24 kHz or higher sources.
- **TTS-generated codes.** Inputs are codes of real speech. An acoustic student's codes will be off-distribution in ways this does not test.
- **Korean or any language outside es/fr/de/en.** "Language-universal" is not tested by this set.
- **Speaker breadth.** Roughly 70 training speakers, all audiobook readers.
- **WASM speed, ONNX parity, brotli size** of the student.
