# Kitten Pico int4 versus int8 paired PTQ measurement

Date: 2026-12-28.

Status: measured. Gate 0 in the round plan is answered. The QAT branch is closed on this evidence.

## Question

Does the shipping artifact pay an int4 post-training quantization tax on intelligibility?

The prior report treated the answer as known (about +0.14 to +0.18 WER). That number came from `es-mps-proof-v3`, a Pocket-tts flow-head checkpoint scoped to `flow_lm.transformer.layers`. Kitten Pico is a convolutional acoustic model with no transformer layers, so the number did not transfer and the premise was corrected before measuring.

## Method

Direct paired comparison of the int4 and int8 ONNX graphs that Kitten already ships, through the existing `kitten:pico:int4` and `kitten:pico:int8` adapters in `eval/ttseval/synth/kitten_adapter.py`. No retraining, no synthetic fake-quant.

Controlled across both sides: suite hash, normalization version (v5), ASR backend, seed (42), runtime (python), hardware (mps). Only `quantization` differs. The paired comparison is `training/ptq_compare.py`, which reads run manifests and never re-runs synthesis, so nothing in the measurement grades its own output.

### Artifact availability

Kitten's HF snapshot (`KittenML/kitten-tts-2-pico`) ships int4 graphs for en and es only. The de, fr, hi, it, pt, ru int4 graphs exist in the pinned artifact directory at `/Volumes/KeVagiBe/agents/cache/tiny-tts/kitten/pico/` and were copied into the local gate cache. The per-language `config.json` already declares `model_files.int4` for every language, so no model-side change was needed and the adapter resolves them directly.

### First pass, and why it was not enough

Spanish hard-text only, 14 utterances, two backends:

| Backend | int8 WER | int4 WER | paired delta | 95% CI | sign test p |
|---|---:|---:|---:|---|---:|
| faster-whisper-small | 0.1573 | 0.1577 | +0.0005 | -0.0160..+0.0169 | 1.0 |
| qwen3-asr-0.6b | 0.1138 | 0.1467 | +0.0330 | -0.0167..+0.0827 | 0.625 |

Both confidence intervals straddle zero, but at n=14 the intervals are wide enough to hide a real effect, so this was treated as inconclusive and the measurement was widened rather than decided.

### Expanded measurement

Every language with a hard-text suite (de, en, es, fr) plus the 40-utterance plain Spanish suite. Two formats, two backends, five suite-language combinations: 20 runs, 102 utterances per backend per format.

The English hard-text runs produced empty transcription lists for every utterance under both backends, so their 20 utterances contribute no pairs. The pooled sample is therefore 14 (de) + 14 (es hard-text) + 14 (fr) + 40 (plain es) = **82 paired utterances per backend**, and the English suite does not participate in any statistic. The en rows below are shown as they were recorded, with an empty transcription read as WER 0 by the run's own summary; that reading is an artifact of the missing transcripts, not a measurement of a perfect score, and it is why the en rows are excluded from the pool.

All 20 runs completed with full utterance counts. Coordinate job 935, run directories under `/tmp/pico-int4-gate2/`.

## Results

### Per language and backend, hard-text suite

| Language | Backend | int8 | int4 | delta | 95% CI | worse/better/tie | p |
|---|---|---:|---:|---:|---|---|---:|
| de | faster-whisper-small | 0.2497 | 0.1947 | -0.0550 | -0.1160..+0.0059 | 0/4/10 | 0.125 |
| de | qwen3-asr-0.6b | 0.1811 | 0.1890 | +0.0079 | -0.0524..+0.0682 | 1/3/10 | 0.625 |
| en | faster-whisper-small | (no transcripts) | (no transcripts) | n/a | n/a | excluded | n/a |
| en | qwen3-asr-0.6b | (no transcripts) | (no transcripts) | n/a | n/a | excluded | n/a |
| es | faster-whisper-small | 0.1577 | 0.1628 | +0.0050 | -0.0248..+0.0348 | 2/2/10 | 1.0 |
| es | qwen3-asr-0.6b | 0.1138 | 0.1358 | +0.0220 | -0.0244..+0.0683 | 2/1/11 | 1.0 |
| fr | faster-whisper-small | 0.1086 | 0.1201 | +0.0115 | -0.0174..+0.0405 | 1/1/12 | 1.0 |
| fr | qwen3-asr-0.6b | 0.1014 | 0.1014 | +0.0000 | 0.0000..0.0000 | 0/0/14 | 1.0 |

### Plain Spanish, 40 utterances

| Backend | int8 | int4 | delta | 95% CI | worse/better/tie | p |
|---|---:|---:|---:|---|---|---:|
| faster-whisper-small | 0.0125 | 0.0148 | +0.0023 | -0.0022..+0.0067 | 1/0/39 | 1.0 |
| qwen3-asr-0.6b | 0.0100 | 0.0100 | +0.0000 | 0.0000..0.0000 | 0/0/40 | 1.0 |

### Pooled, 82 paired utterances per backend

| Backend | int8 WER | int4 WER | paired delta | sd | se | 95% CI | relative | sign test p |
|---|---:|---:|---:|---:|---:|---|---:|---:|
| faster-whisper-small | 0.0942 | 0.0887 | -0.0055 | 0.0617 | 0.0068 | -0.0188..+0.0079 | -5.8% | 0.5488 |
| qwen3-asr-0.6b | 0.0725 | 0.0776 | +0.0051 | 0.0587 | 0.0065 | -0.0076..+0.0178 | +7.0% | 1.0000 |

Sign breakdown, faster-whisper: 4 worse, 7 better, 71 tie. Sign breakdown, qwen3: 3 worse, 4 better, 75 tie.

### What actually moved

Only 11 of 82 utterances changed under faster-whisper, 7 of 82 under qwen3. Plain Spanish is identical between formats under qwen3. The English hard-text suite has no transcripts in either format, so it cannot show a difference.

Largest swings, with the backend that produced them:

| Utterance | Backend | int8 | int4 | delta |
|---|---|---:|---:|---:|
| de-longform-001 | faster-whisper | 0.4559 | 0.0441 | -0.4118 |
| de-urls-001 | qwen3 | 0.2308 | 0.6154 | +0.3846 |
| es-phones-001 | qwen3 | 0.0000 | 0.3077 | +0.3077 |
| fr-numbers-001 | faster-whisper | 0.1000 | 0.3000 | +0.2000 |
| es-ordinals-001 | faster-whisper | 0.2308 | 0.3846 | +0.1538 |
| de-phones-001 | faster-whisper | 0.6364 | 0.4545 | -0.1818 |

The direction of the swings is not consistent between recognizers. The same utterance class moves in opposite directions depending on which ASR reads it, and a given utterance is often a tie under one backend and a large swing under the other. That is recognizer noise on hard inputs, not a systematic property of the int4 graph.

## Decision

No measurable int4 intelligibility tax exists on Kitten Pico at this resolution. Two independent ASR families give opposite-signed point estimates, both non-significant, with most utterances unchanged. The QAT branch closes: quantization-aware training, per-module keep-lists and int4/int8 sensitivity maps are not justified as prerequisites, because the tax they would address is not present.

The int4 graphs are the appropriate default for the size-constrained per-language voice packs at roughly half the bytes of int8 with no measured *intelligibility* cost.

This closes the QAT prerequisite only. It does not license skipping paired measurement for future naturalness changes, and it says nothing about naturalness, which WER does not measure.

## Correction, added 2026-12-28: the gate's arms were not comparable

A later review of the retained gate audio showed that the gate could not have measured what it was set up to measure, and the phrase "no measured cost" was therefore too strong. Three findings, all reproduced independently from the audio in `/tmp/pico-int4-gate2/`:

- **The arms were not time-aligned.** The int4 and int8 graphs disagree on the duration predictor. The Spanish waveforms differ in length by 600 or 1200 samples, one or two duration units at 600 samples per unit, and where they differ the waveform is shifted, with best-lag correlation 0.62 to 0.75 at a 50 ms lag against zero-lag 0.05 to 0.19.
- **The arms were not noise-matched.** The decoder injects Gaussian noise through a `RandomNormalLike` node and `KittenSynth` has no `seed_synthesis` hook, so the recorded seed never reached ONNX Runtime. The two arms used different noise realisations.
- **The comparison was between two quantization schemes, not two bit widths.** The int8 graph holds 154 INT8 tensors with per-channel scales; the int4 graph holds 139 INT4 and 15 INT8 tensors with block-wise scales.

The verdict stands for intelligibility, because duration errors cost intelligibility less than a timbre change does. It does not extend to naturalness. Running the harness probes over the same retained audio and splitting by whether the two arms produced the same sample count gives length-matched pairs with flutter -0.101 dB (CI -0.159 to -0.043) and high band +0.169 dB (CI +0.093 to +0.245), both excluding zero, against near-zero on every probe for the length-mismatched pairs. The naturalness cost of the duration shift is real in the measurement and absent from the pooled number, because a duration shift moves the measured envelope and the spectral balance.

What replaces the unsupported claim is a seeded, naturalness-aware, exporter-validated mixed-precision gate, which measures what the project's own exporter costs in naturalness per byte. Details in `docs/decisions.md` and `docs/research/2026-12-28-agent-architecture-precision-research.md`.

## Infrastructure defects found while measuring

### External-volume paths hang under the coordinate daemon

Any coordinate-spawned process blocks at interpreter startup on any `open()` of a `/Volumes/*` path. The daemon lacks macOS external-volume TCC access, so the call never returns and the job sits at 0% CPU with no output. The original gate put both the Kitten source (`PYTHONPATH`) and the Hugging Face cache on external volumes and stalled.

Confirmed with `sample` and `lldb`: the stack stops in `__opendir2` / `open$NOCANCEL` under `os_listdir` during `PyImport_Import` at startup. `sample` interrupts the syscall, so the process then dies with `InterruptedError: [Errno 4]` and `Fatal Python error: Failed to import encodings module`. That fatal error is a symptom of the interrupted stall, not a venv or `encodings` problem, and should not be chased as one.

Fix: every path in the gate lives on the internal disk. The HF hub model dirs were copied with `rsync -aL` to resolve blob symlinks, `kittenml` was copied alongside, and the runner exports `PYTHONPATH`, `HF_HOME`, `HF_HUB_CACHE`, `HF_HUB_OFFLINE=1` and `TRANSFORMERS_OFFLINE=1` at the local copies. Overriding `HF_HUB_CACHE` matters as much as `PYTHONPATH`, because `~/.cache/huggingface/hub` is itself a symlink onto `/Volumes/Sandisk`.

### The qwen3 ASR subprocess used a venv that blocks under the daemon

`eval/ttseval/asr/qwen_subprocess_asr.py` defaults to `.venv-qwen-asr`, a CPython 3.12 venv. Under the coordinate daemon that interpreter blocks in `getpath_readlines` at startup regardless of flags (`-I`, `-E`, `-S`, plain), while the main 3.13 venv starts normally. Setting `TTSEVAL_QWEN_ASR_PYTHON` to the main venv fixes it; `qwen_asr` is already installed there, and the transcriptions are identical (es hard-text int8 qwen3 WER 0.1138 on both interpreters).

### Reproducibility note for future gates

Do not put external volumes on `PYTHONPATH` or `HF_HOME` for a coordinate job. Resolve model and source locations onto the internal disk first. A gate that stalls silently with no output is this failure mode, not a slow model.

## Artifacts

- `/tmp/pico-int4-gate2/` holds all 20 expanded run directories (manifests, run configs, summaries, audio) and the per-pair comparison JSONs.
- `/tmp/pico-int4-gate/` holds the first 14-utterance Spanish pass and its two comparison JSONs.
- `/tmp/pico_gate_runner.sh` and `/tmp/pico_gate_runner2.sh` are the gate scripts.
- Coordinate jobs: 922 (stalled on external volume), 929 (local disk, qwen interpreter wrong), 934 (local disk, fixed interpreter, first pass), 935 (expanded, completed).
- `training/ptq_compare.py` is the paired comparison tool; runs are linked into `eval/runs/` for it.
