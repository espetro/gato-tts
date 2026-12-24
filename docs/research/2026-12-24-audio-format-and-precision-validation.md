# Validation: audio format and training-precision advisories vs measured reality

2026-12-24. Two widely-circulated advisory blocks (formats for STT/TTS training;
mixed-precision/pruning memory optimizations) validated against measurements
in this repo. Method note: the advisories are datacenter-GPU-generic; our
constraints differ on three axes that invalidate much of them — we train on
mimi continuous latents rather than waveforms, memory is not the binding
constraint (proof peak 2.06 GB fp32), and the optimizer is Muon, not AdamW.

## Format advisory: what survives measurement

**The decisive structural fact the advisory misses**: pocket-tts training does
not fit waveforms. The flow head trains on continuous mimi latents
(`encode_to_latent`, 32-dim at 12.5 Hz), so opus artifacts only matter insofar
as they survive mimi's own encoder — which discards far more information than
opus-32k does. The correct question is not "is opus bad for TTS" but "what does
opus bitrate cost through the mimi bottleneck".

**Measurement** (single studio sample, vctk/p225_023, worst case since clean
speech exposes codec sensitivity; in-the-wild corpus noise makes the marginal
cost smaller). Opus re-encodes of the flac master, compared in latent space
against the flac reference after `encode_to_latent` on MPS:

| input | latent rel-L2 vs flac | cosine distance | storage MB/h |
|-------|----------------------|-----------------|--------------|
| opus-24k | 0.091 | 0.0041 | 10.8 |
| opus-32k | 0.075 | 0.0028 | 14.4 |
| opus-48k | 0.063 | 0.0020 | 21.6 |
| opus-96k | 0.015 | 0.0001 | 43.2 |
| flac (lossless) | 0 (reference) | 0 | ~86 |

Context anchors: rel-L2 1.27 = total content mismatch (reversed speech);
the 24/32/48k ladder clusters at 6-9% latent distortion with a sharp knee to
1.5% at 96k. Harness caveats: one speaker, one sample; mimi's public integer
`encode()` is unrelated to the training path and additionally does not work
without the pocket checkpoint weights (`get_mimi(None)` yields a broken
encoder on CPU and MPS alike — harness trap, not a model defect).

**Verdicts on the advisory's claims**:

- "Train TTS on FLAC masters or 96-128k opus" — directionally validated but
  the magnitude is much smaller than waveform-space reasoning implies, because
  mimi is the dominant information bottleneck. At 96k the residual cost is
  1.5% latent distortion; at 32k it is 7.5% worst-case.
- "Pre-tokenize and store only codec tokens, 50-100x smaller" — ALREADY OUR
  ARCHITECTURE, with a nuance: continuous latents at fp32 are ~11.5 MB/h,
  and the upstream loader still reads short raw-audio stitch windows at train
  time (random cut points per epoch, not precomputable), so waveform access
  cannot be fully eliminated without loader surgery.
- "Opus decode bottlenecks GPU training" — FALSE AT OUR SCALE, measured:
  soundfile windowed reads of our opus files cost 3.5 ms each in IO threads
  against 2.17 s/step GPU-bound steps.
- Hybrid lossless+lossy containers — agreed irrelevant, no further test.
- The double lossy-generation concern stands independently of bitrate:
  harvest-at-extraction is the one generation we control; choosing 32k there
  bakes in the 7.5% worst-case distortion permanently.

**Operational decision**: keep the completed es/fr 32k harvests (sunk,
in-the-wild cost is lower than the studio worst case, and the benchmark's WER
metric is largely insensitive to mild codec artifacts). The remediation path
if final ttseval quality disappoints: re-harvest at 96k (1.5% distortion,
43 MB/h, still half of flac) — no flac needed at any point since soundfile
reads opus with correct seeking, making the flac training-form requirement
a sphn-only artifact, patchable in one function when storage pressure
actually binds.

## Precision advisory: mostly inapplicable, two useful items

- Activation checkpointing, 8-bit optimizers, fp8, FlashAttention:
  INAPPLICABLE OR UNNEEDED — training peaks at 2.06 GB fp32 (memory is not
  the constraint; machine tenancy is), the optimizer is Muon (already lighter
  than AdamW: one state buffer, and measured superior under int4 in the QAT
  spike), fp8 needs Ada/Hopper (we are MPS + T4), and torch SDPA already
  dispatches fused attention kernels where the backend provides them.
- LoRA: not needed for memory, but architecturally interesting for the
  multi-language deliverable (one base + per-language adapters vs full
  per-language finetunes). Parked: changes training semantics and the
  artifact shape; full finetunes are the current plan and simpler to
  benchmark. Revisit if shard composition becomes a requirement.
- Sequence packing: ALREADY PRESENT in effect — the upstream loader
  length-buckets batches (sorts pools by row length).
- Structured pruning (Minitron-style width/depth prune + recovery finetune):
  the ONE genuinely relevant idea for the deliverable's size axis. Composes
  with int4 quantization (orthogonal levers: fewer weights vs smaller
  weights). Backlog candidate behind the int4 PTQ tax gate: if int4 PTQ is
  near-lossless, depth/width pruning is the next size lever to measure, with
  the same ttseval gate discipline.
- bf16: remains what it was — an unverified-numerics speed/memory lever we
  do not currently need, not a substitute for quantization (which targets
  artifact size, not training memory).
