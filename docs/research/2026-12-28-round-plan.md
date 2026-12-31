# Round plan: naturalness, measurement and the training stack

Date: 2026-12-28. Status: plan agreed in the review interview, not yet executed.

This is the plan that follows from the naturalness research (`2026-12-27-naturalness-sota-review.md`),
the technology comparison (`2026-12-28-technology-comparison.md`), the external-chat corrections
(`2026-12-28-gemini-review-and-prosody.md`), the architecture survey (`2026-12-28-architecture-survey.md`)
and the quantization audit (`2026-12-28-quantization-mps-audit.md`).

## 1. What this round is

Two things, in this order:

1. **A better product.** Per-language sub-10MB voices that sound less robotic, with the
   measurement apparatus that proves it and a training stack that is clear, typesafe and portable
   between Apple Silicon and CUDA.
1. **Criteria for a later paper.** No submission deadline this round. The output is the
   instrument and the evidence that a future paper would need.

The `tiny-tts` five-language sub-10MB artifact plan (Milestone 0 to 8 in
`~/Documents/tiny-tts-iteration-plan.md`) is **paused, not abandoned**. It stays at M0.

## 2. Where we actually are

| Axis | Our value | Comparable | Source |
|---|---|---|---|
| Intelligibility, Catalan | 20.8% female, 20.3% male WER | human 17.3%, Piper 18.6% | `2026-12-27-natural-voices.md` |
| Intelligibility, Galician | 19.0% / 23.4% WER | human 18.2% | same |
| Intelligibility, Basque | 39.0% / 41.4% WER | human 35.2%, Piper 32.4% | same |
| Intelligibility, Polish | 5.0% / 4.0% WER | human 7.0%, Piper 2.9% | `ops/pico/release/pl.json` |
| Intelligibility, Dutch | 11.9% / 16.2% WER | human 4.4%, Piper 3.8% | `ops/pico/release/nl.json` |
| Naturalness, Catalan female | 2.52 UTMOS | 3.41 to 3.48 after a published repair | `2026-12-28-technology-comparison.md` §3 |
| Naturalness, Galician female | 2.68 UTMOS | human 3.77 | same |
| Rhythm | durations 30% less variable than human | the largest measured gap | same |
| Pause control | punctuation reaches the model, assigned duration unmeasured | | same §5 |
| Size | 4.0 MB int4 | under budget | `docs/releases.md` |
| Native listeners | **zero** | 30+ per condition for a paper | same §6 |

The product is real and shipped: five languages on Hugging Face as `espetro/gato-tts-{ca,eu,gl,nl,pl}`,
playable in the browser at `ops/hf_space`. Greek and Indonesian packs exist with pending scores.

**The gap that undermines everything else is that no native listener has heard any of it.** Every
naturalness number in this project is a proxy, and arXiv 2609.13150 shows that reference-free
quality predictors are close to chance on clean synthetic speech. Polish is the strongest pack
and Dutch male is the weakest, and both facts come from ASR, not from ears.

## 3. The plan, in phases

Each phase has a gate. A phase that does not clear its gate stops, and its result is written down
whether it passed or failed. Nothing starts in a later phase while an earlier one is open.

### Phase 0. Spikes, time boxed

Two spikes, each with a written verdict and a stop.

**0a. MLX model layer.** The quantization audit found that base torch has no int8 kernel on MPS
(`aten::_int_mm` is not implemented for MPS, and quantized tensors cannot move to MPS at all),
that torchao's MPS paths are a dequantization fallback rather than low-precision compute
(int8 activations measured 113x slower than a dense bf16 matmul), and that MLX 0.33.0 has genuine
int4 and int8 Metal kernels that beat bf16 on forward (0.031 ms against 0.042 ms).

The boundary is the **model layer only**, per the user's directive: keep all code the same,
build different only at the model layer, share the training pipeline and the model weights through
safetensors, maximize reuse. The audit already shows this boundary is narrow and mechanical:

- `mx.load()` reads Kitten's safetensors checkpoint directly, 553 tensors.
- iSTFT parity is exact, max abs difference 8.9e-08 between `mx.fft.istft` and `torch.istft`.
- conv1d parity is 9.5e-07, and needs two mappings, both required: weight
  `(out, in, k)` to `(out, k, in)`, and input `(N, C, L)` to `(N, L, C)`.
- LSTM needs one mapping: `Wx` = `weight_ih`, `Wh` = `weight_hh`, bias = `bias_ih` + `bias_hh`,
  and our bidirectional predictor needs two MLX LSTMs with concatenated outputs.
- The checkpoint stores weight-normalized convolutions (`weight_g` plus `weight_v`), so the port
  must re-pack them into plain weights.
- MLX has every layer we need, including `mlx.optimizers.Muon` and `AdamW`, which matters because
  our own QAT spike found Muon materially better than AdamW under int4.

So the spike is: one Pico predictor layer, ported with the three layout maps above, training on
real data, measured steps per second and peak driver memory against the torch bf16 baseline, with
weights exchanged through safetensors both ways. **Kill criterion:** MLX does not beat torch bf16
by at least 30% on steps per second at equal batch and equal loss, then MLX is dropped and the
round runs on torch bf16. Everything outside the model layer stays torch either way.

**0b. Architecture shortlist.** Already delivered in `2026-12-28-architecture-survey.md`. The
outcome is not a port. It is the finding that exactly two systems fit under 10MB per language
today (our Kitten Pico, and Pocket TTS's 6.9M distilled English model), that small_tts is a
licence trap, and that the acoustic-versus-phoneme question is a data question rather than an
architecture question. The consequence for this round is one experiment, in Phase 3.

### Phase A. Measurement

The rule from `AGENTS.md` is that nothing grades itself, and `eval/ttseval` currently computes
only WER and CER (`eval/ttseval/score.py:117`) while `ops/pico/natural.py` computes UTMOS22 plus
five prosody probes **outside** the harness. A release can currently ship with a collapsed pitch
range. This phase closes that gap.

**A1. Naturalness probes inside the harness.** Move the UTMOS22 and pitch, jump, flutter, rough
and high probes into `eval/ttseval` as first-class metrics, so every scored run carries them.
`UTMOS22 strong` (MIT) is already registered as an evaluation instrument in the provenance
register. The probes are diagnostics, not gates: arXiv 2609.13150 puts them near chance on clean
synthetic speech, so they are reported with a reference distribution per language and never
thresholded on an absolute value.

**DONE 2026-12-28.** The probes live in `eval/ttseval/naturalness.py` and run on every scored run
as `naturalness/<probe>` rows, and `ops/pico/natural.py` imports them so the two cannot drift.
They reproduce the previously cached values exactly, which is pinned in
`eval/tests/test_naturalness.py`. The per-language reference distributions are in
`eval/ttseval/references/{ca,gl,pl}.json`, built from 50 held-out human recordings per language.
The paired comparison lives in `training/ptq_compare.py`, which reports per-probe deltas with
intervals over the same sentences on both sides. The rows are marked `gate: false`, because the
probes are diagnostics and the shipping gate is listener preference. Details:
`docs/decisions.md`.

**A2. Suites for the released languages.** `eval/ttseval/suites/` holds `hardtext-{de,en,es,fr,ko}`
and `plain-es`. Our five shipped languages have no suite, so **the released packs cannot be gated
by the harness today**. Add hard-text and plain suites for ca, eu, gl, nl, pl, el, id, matching
the categories in the iteration plan: numbers, dates, currencies, ordinals, URLs, emails, phone
numbers, abbreviations, homographs, proper names, long paragraphs of ten sentences or more,
punctuation edge cases and script mixing. The long-paragraph category matters because Kitten's
own failure is the six-sentence class.

**A3. Enriched pack format, additive and versioned.** `ops/pico/prepare.py` stores int16 audio and
WORLD-harvested F0; loudness is computed on the fly in `collate` from a mel transform. Add, as
new files alongside the existing ones so that every current pack still loads: per-frame energy,
voiced probability, spectral tilt, silence and pause boundaries, and a second pitch extractor to
cross-check the WORLD harvest, because `ops/pico/train.py:mend` currently repairs octave errors by
hand. Store fp16. Write a format version into `rows.jsonl`. This is a prerequisite for A4 and for
the emotion work.

**A4. Control-response probe.** The question the user asked is whether human-sounding is
configurable the way emotion is. The honest way to answer is to measure the response, not to
argue. Sweep the style vector's prosody half and the `speed` scalar over their ranges, and for
each sweep point record F0 mean and range, RMS loudness, speech rate, spectral tilt, plus the
existing probes. The result is a table: which control moves which probe, by how much, and whether
the movement is in the human range. Where the answer is "not configurable", that is a finding
worth more than a feature.

**DONE 2026-12-28.** The probe is `eval/ttseval/control.py` and the runner is
`python -m ttseval.control_runner --pack LANG`. It sweeps the prosody half and the timbre half of
the style vector by interpolating between the pack's own two voices, plus the `speed` scalar, and
records the prosody probes plus level and rate at each point. The style vector's split was read
off the exported graph: the Slice nodes cut at 128, and the first half feeds the duration, F0 and
energy predictors while the second feeds the decoder's AdaIN layers.

The result for the three gating languages is in `eval/ttseval/control/{ca,gl,pl}.json`. The
`speed` scalar is the only control that behaves like a control. The style halves move pitch and
loudness weakly and non-monotonically, and at the extremes every control leaves the human range on
several measurements at once, so the controls have no safe middle. Details: `docs/decisions.md`.

**A5. Listener instrument.** Paired A/B preference, not MOS, because the pool is acquaintances
and MOS needs a scale and instructions that a five-minute session cannot carry. Same sentence,
two clips, pick one. Twenty pairs per listener, under five minutes, one language per listener and
only their own. Progress bar and an end-of-session score for the gamification. Every response
stored with the clip hashes so a larger panel can re-score later. Report as directional
instruments with confidence intervals. Paper-grade listening (30+ listeners per condition, paired
CMOS, Bonferroni-corrected Wilcoxon) is a separate, later and paid step.

**DONE 2026-12-28.** The instrument is `eval/ttseval/listener.py`, the runner is
`python -m ttseval.listener_runner`, the analysis is `python -m ttseval.listener_analysis`, and the
procedure for the person running the sessions is `docs/listener-instrument.md`.

The page is handed the pair table without the key, so it does not know which side is the
candidate. It stores the hash of each side it played and the side the listener picked, and the
analysis resolves that against the key. The analysis checks the hashes in every response, re-hashes
every clip on disk, keeps ties as their own count, and never pools languages. The preference share
carries a Wilson interval, because the normal approximation is wrong at the small counts this
instrument lives at.

Building it turned up two defects that would have produced wrong numbers quietly. The page counted
the answers before pushing the new one, so the answer was never stored and the progress bar never
moved, and the script looked for `data-side="a"` while the buttons carried `data-side="A"`, so
the first click threw. Both were found by driving the real page in a real browser
(`runtime/web/test/listener_page.test.mjs`), not by reading the code.

It also turned up a defect in the packs: the exported Kitten graph carries a `RandomNormalLike`
node, so the same pack and sentence do not produce the same waveform twice unless the runtime is
seeded. The runner now seeds both sides, and rebuilding an instrument with the same seed produces
byte-identical clips. Details: `docs/decisions.md`.

**A6. Reference set.** Three-way comparison on the same sentences: our current release, the new
candidate, and stock Kitten Pico for that language. Human recordings from the provenance register
are the fourth anchor where they exist. Preference against our own release is the ship gate;
preference against stock Kitten is the headline metric. Tier 2 references (Qwen3-TTS and one other
large multilingual model) are language-mismatched for most of our targets and are labelled as
such; they calibrate what natural prosody sounds like, they never gate.

### Phase B. Zero-training wins

Each of these is a change to inference or to the exported weights, tested against the Phase A
instrument. Each is separately reversible.

**B1. Cepstral post-filter.** arXiv 2612.24460 verified its own diagnosis by multiplying the
predicted cepstral coefficients by 1.25 at synthesis; a listener preferred it and 1.5 was too
much. This is a direct test of our decoder hypothesis at zero training cost.

**B2. Pitch hygiene.** arXiv 2612.24460 §6.3 measured out-of-range voiced frames falling from
60-68% to 0-3% after a pause and edge pitch fix, plus a 7-frame smoothing filter that took
pitch turns per second from 20.7-32.9 down to 9.0-16.0. Our `mend` already does part of this.

**B3. Prosody-half ablation.** `blend.py` takes the sound half from Kitten and the rhythm half from
our own speakers, and the measurement shows the prosody half is alive and varies as much as the
timbre half, so it is being thrown away. The StyleTTS 2 ablation page explains why our earlier
null result was expected: the prosodic style encoder affects sound quality, while rhythm and pauses
live in the duration predictor. So the experiment is about the style channel, not the rhythm, and
it should be measured with the control-response probe from A4.

**B4. Duration variance.** Our durations vary about 30% less than human speech, which is the
largest single measured gap. Two candidate mechanisms: stochastic duration sampling (VITS
arXiv 2106.06103 §2.2.2 argues a deterministic predictor cannot express varying speaking rates),
and a phrasing model (arXiv 2206.14165: a separate binary pause-after-word classifier
conditioning the duration model, significant with 120 listeners, and over 20% of pauses happen at
word boundaries with no punctuation). Both are cheap to test.

### Phase C. Training

**C0. Memory, measured on our real model.** Before any training change, the memory plan is built on
our own measurement rather than on generic advice. On the real Kitten Pico Spanish checkpoint, batch
16, one forward and backward step:

| `--stretch` | audio length | driver memory after forward | live after forward |
|---|---|---|---|
| 16 | 0.40 s | 2.265 GB | 1.830 GB |
| 32 | 0.80 s | 3.038 GB | 2.718 GB |
| 64 | 1.60 s | 4.737 GB | 4.274 GB |

Live memory collapses after the backward pass, which is the signature of saved-for-backward
activations. Activations dominate and they scale with `--stretch`. By contrast the model is 7.24M
parameters, so weights are 14.5 MB at bf16, 7.2 MB at int8 and 3.6 MB at int4, and the AdamW fp32
master copy plus two moments is 86.8 MB. Weight quantization cannot move a gigabyte-scale footprint.

Three of the four techniques suggested by external advice are **already in our code**, so they are
not work items:

- Critics already train on a random audio stretch, not full utterances: `ops/pico/train.py:152`
  allocates `SEG * 600` samples, `collate` picks a random stretch per row, and line 242 slices the
  critics to every other row inside a 0.8 s window. Lowering `--stretch` shrinks the critic window
  at the same time, so one flag covers both.
- The MPS cache is already cleared at a threshold, `train.py:419-420` calls
  `torch.mps.empty_cache()` when driver memory exceeds 9 GB.
- Gradient accumulation already exists as `--piece`, which splits the step into pieces each with its
  own backward, so peak activation memory scales with `--piece` rather than `--batch`.

The one technique we do not have, and the highest-value memory lever left, is **activation
checkpointing** of the decoder, and it is now measured. With the decoder's noise seed fixed so that
losses are identical across modes:

| Mode | ms/step | live after forward | driver after forward |
|---|---|---|---|
| baseline | 995.2 | 4.071 GB | 4.718 GB |
| `save_on_cpu(device_type="cpu")` | 9615.2 | 0.203 GB | 1.631 GB |
| `checkpoint(use_reentrant=False)` | 1195.3 | 1.250 GB | 2.545 GB |

**Corrected 2026-12-28, see section 6.1 of the device plan.** The table above measures live memory
after the forward pass, which is not the same as the peak of a full step. Checkpointing the whole
decoder turns out to be a peak-memory no-op (3.238 GB against 3.230 GB), because backward rebuilds
the entire activation tape inside the region. Checkpointing each generator submodule instead cuts
the measured peak to 1.082 GB, 67% less, for 1.29x compute, with bit-identical forward output and
bit-identical decoder gradients.

The deterministic-noise caveat is also resolved, and not with a knob. The decoder injects Gaussian
noise in its forward (`SourceModuleHnNSF`, `noise_std=0.003`), and `torch.utils.checkpoint` does not
track the MPS generator, so a whole-decoder checkpoint redraws that noise during recomputation and
changed 367 of 467 gradients by more than 1e-6. Wrapping the generator's submodules instead leaves
the noise draw outside every checkpointed region, so recomputation never redraws it and the
gradients are exactly equal.

**Disk offload is the last rung of the degradation ladder, and the reason is measured.** A 34 MB
tensor write to disk took 7.5 ms and the read took 7.5 ms (4.46 GB/s both ways), against 4.3 ms for
the MPS-to-CPU-to-MPS copy of the same tensor, so disk is roughly ten times slower than the
in-memory path and it also grows a file per saved tensor per step. Apple Silicon has one unified
memory pool, `iogpu.wired_limit_mb` is 0, and swap here is 2 GB total with 1.14 GB already used, so
"CPU offload" cannot create capacity that does not exist, and a swap spike becomes a stall rather
than a saving. Offload is therefore kept as a fallback and a safety mechanism, never as an
optimization: it is the mechanism that stops an OOM from killing a run, not a way to make it fast.

**`save_on_cpu` works on MPS but costs 9.7x wall-clock**, so it sits after the cheaper rungs of the
ladder. On unified memory it moves tensors to a different allocator in the same RAM, which is a
scheduling win rather than a capacity win, and the copy dominates. It requires
`device_type="cpu"`, because the parameter's default is `"cuda"`.

The ladder on an out-of-memory error is: reduce the piece size, then the stretch, then the
micro-batch, then `save_on_cpu`, then disk, recording every step. The 8 GB target is reachable
without any offload at all: stretch 32 with batch 8, or stretch 16 with batch 16, fits comfortably
given a 7.24M-parameter model. So for lower-resource machines the answer is the segment length and
the piece size, and the offload rungs exist for the case where even those are not enough.

**C1. Wire the training code onto the existing contract.** `training/runconfig.py` and
`training/dtypesel.py` already implement backend-as-config: invariant training semantics,
per-backend resources, a cross-backend `invariant_hash` tying the MPS proof to the CUDA run,
compute-capability-based bf16/fp16 selection, pydantic validation. But `ops/pico/train.py`, which
produces every released pack, does not import them. It has `--device mps`, `--batch 16`, no dtype
policy and no invariant hash. The gap is wiring, not a new framework.

A detail worth naming: `ops/pico/train.py` runs **fp32 with no autocast at all**, while
`training/pilot.py` and `training/pocket.py` already have the autocast policy. The later
measurement changed the conclusion this section reached: bf16 is **not** the right default for our
own loop, because MPS has no native bf16 convolution kernel at useful widths and this model is
convolution-dominated. On the real Pico decoder, forward and backward at batch 16 and stretch 64,
fp32 took 1188.3 ms and bf16 took 1408.0 ms, so bf16 is 0.84x. The MPS default therefore stays
fp32, and the pack-producing loop keeps its current dtype. The full measurement, and the
measurement trap that made an early version of it wrong, are in
`2026-12-28-device-speed-and-memory-plan.md`.

Two corrections to the existing policy, both from measurement on this machine:

- `training/dtypesel.py` said MPS bf16 and fp16 numerics and speed are "not verified". They are now
  measured, and the measurement went the other way from what was expected: bf16 is **slower** than
  fp32 on the real model on MPS (0.84x), so fp32 stays the MPS default. The docstring, the reason
  string and the test now all carry the measurement, so the policy is not re-litigated from the
  earlier toy-layer probe.
- Int8 and int4 *weight training* is **out of scope for this round**, and the reason is the
  measured ROI, not a guess: the model is 7.24M parameters, so int8 weights save 7.3 MB while
  activations alone reach 4.27 GB at batch 16 and stretch 64. Int4 and int8 remain for
  export, where they are proven near-lossless (95-99% of durations identical to fp32, speaker
  similarity 0.996 to 0.999). If low-bit *training* is ever wanted for memory, the target is
  activations and optimizer state, which is what COAT (ICLR 2025) and the integer-only training
  literature attack, not weights. That is a different project and it is not this one.
- Int8 and int4 *weight training* is **out of scope for this round**, and the reason is the
  measured ROI, not a guess: the model is 7.24M parameters, so int8 weights save 7.3 MB while
  activations alone reach 4.27 GB at batch 16 and stretch 64. Int4 and int8 remain for
  export, where they are proven near-lossless (95-99% of durations identical to fp32, speaker
  similarity 0.996 to 0.999). If low-bit *training* is ever wanted for memory, the target is
  activations and optimizer state, which is what COAT (ICLR 2025) and the integer-only training
  literature attack, not weights. That is a different project and it is not this one.

**C2. Statistic-matching losses.** arXiv 2612.24460 §3.1 compares a *statistic* of the output to
the same statistic of the recording rather than frame-to-frame distance, because the frame-to-frame
variant flattens melody. Envelope-spread loss, weight 5, raised spread from 0.68-0.82 to
0.89-0.99 of the recordings; pitch-movement loss on a 25-frame moving average took movement from
0.6-0.8 to 0.72-1.07. The published naturalness gain was +0.15 UTMOS over 6000 to 20000 steps,
with WER unchanged. Pulse-shape loss was a negative result in that paper and is left out.
Our own decoder averaging was worth +1.03 to +1.80, which is larger, and the difference is that
they fixed the cause while we worked around the symptom. Doing both is defensible.

**C3. Data curation.** arXiv 2410.13357 measures an interior optimum for Catalan Common Voice:
UTMOS 2.82 at 800h, 2.92 at 200h, **2.94 at 100h**, 2.90 at 50h. Quality and balance beat
quantity, so the lever is filtering down, not padding. arXiv 2207.01507 finds an interior optimum
in speaker count too, with 10 speakers beating 4 and 16, and a female-speaker preference.

### Phase D. Composition

**D1. MoE spike.** A router over eight complete per-language models is a dispatcher and saves no
bytes. `ops/pico/pico.py:29` loads per-language configs and weights, `ops/pico/phonemes.py`
dispatches per-language converters, and `ops/pico/export.py` writes into Kitten's per-language ONNX
graph by matching tensor values against the released fp32 weights. Nothing in the shipped graph
accepts a language id. The honest MoE version is a shared trunk with per-language heads and a
language router, and the measurement is three numbers: total bytes against N separate packs,
per-language WER against the unmerged packs, and real-time factor. **Kill criterion:** under 25%
byte savings or any WER regression, then the MoE is a negative result and we ship per-language
packs. It runs last, after Phases A to C have produced numbers to compare against.

**D2. Pocket-family student.** The one architecture experiment this round allows. `tiny-tts`
already trains on a pinned `kyutai-labs/pocket-tts` fork through `training/pocket.py`, and Kyutai
published the staged distillation recipe in their 2026-10-20 blog, where gradual pruning plus
distillation scored 4.357 UTMOS against 3.703 for a one-shot cut. The 6.9M distilled English model
is the only permissive acoustic system under the byte budget. This is a challenge to our setup,
not a replacement for it.

## 4. What is deliberately not this round

- int8 and int4 weight training is deferred for a measured reason: the model is 7.24M parameters, so
  weights are 14.5 MB at bf16 and 7.2 MB at int8, while activations alone reach 4.3 GB at batch 16
  and stretch 64. Weight compression cannot move that footprint. The one genuine low-precision path,
  MLX, is tested in Phase 0a for wall-clock speed rather than memory, and that is what the spike is
  allowed to claim if it wins.
- **Switching to an acoustic architecture.** No permissive teacher covers ca, gl, eu, pl, el, id or
  ms, so an acoustic student would have to learn pronunciation from our own small data, which our
  rule-based IPA front ends already encode for free. The eight converters in `training/ipa*.py` are
  an asset, not legacy.
- **Voice cloning as a size strategy.** It moves bytes rather than removing them: the model grows
  4.6M to 5.0M, a speaker encoder is added, and small_tts's speaker encoder carries CC BY-SA 3.0,
  which the register bans from a shipping chain. Fine-tuning our existing model to a new speaker
  takes four minutes and raises similarity by 0.10 with zero change to the shipped artifact. The
  current 256-dim style vector already separates voice identity from model weights, so the
  decomposition we want largely exists.
- **Emotion and accent conditioning.** Measured this round (A4), decided later. The StyleTTS 2
  route needs style diffusion and SLM adversarial training, and the ablation page attributes
  prosody and pause naturalness to exactly those two mechanisms.
- **Collecting speaker recordings.** The protocol comes first: consent text, a permissible licence
  (CC0 or CC BY 4.0), the recording spec, and the register row template. Recording before that
  creates data we cannot ship.
- **A paper submission.** The criteria and the instrument are the deliverable.

## 5. Data and licence status for the round

| Item | Licence | Status | Note |
|---|---|---|---|
| Kitten TTS 2 Pico/Nano/Mini | Apache-2.0 (code and weights, HF tags) | accepted | our shipping base is clean |
| UTMOS22 strong | MIT code and weights | accepted for evaluation | A1 |
| Pocket TTS code | MIT | accepted | D2 |
| Pocket TTS weights | CC-BY 4.0, gated | accepted-with-attribution | D2, attribution in NOTICE |
| small_tts (arXiv 2612.24460) | **PolyForm Noncommercial 1.0.0**, weights NC | research-only | the paper's Apache claim covers `src/tiny_voca` only |
| wavlm-base-plus-sv (small_tts speaker encoder) | CC BY-SA 3.0 | rejected for shipping chain | share-alike |
| Qwen3-TTS-12Hz tokenizer | Apache-2.0 code, 114.3M decoder params | not shippable in budget | reference only |
| Common Voice 17.0 | CC0 | accepted | ca, eu, gl, pl, el, id |
| CV 16.1 Catalan | CC0 | accepted | |
| CRPIH_UVigo-GL-Voices | CC BY 4.0 | accepted-with-attribution | |
| FestCat | CC BY-SA | research-only | scores work, never trains |
| ParlaSpeech-PL | CC BY-SA | rejected | |
| VoxPopuli Polish | CC0 tag plus EP notice | candidate | 111h formal parliamentary speech; attribution/source URLs must be carried; quality and alignment unchecked |
| CML-TTS Polish | CC BY 4.0 | candidate | 8.32h female, top-up for Polish |
| Clarin-PL Studio | CC BY 3.0 | candidate, own check needed | 56h, top-up for Polish |

Polish is the weakest link in the data plan, not the weakest language. Our selection is 12 women
(4.3h) against 9 men (16.3h) from a corpus that is 60% male. The top-up sources are listed above.

## 6. The stopping rule

A change ships when all three hold:

1. Every naturalness probe in `ops/pico/natural.py` runs inside `eval/ttseval` and gates releases,
   satisfying the rule that nothing grades itself.
1. Listener preference for the candidate over the currently released pack in at least two of the
   three gating languages (Catalan, Galician, Polish), with the interval reported.
1. No WER regression beyond the human-reference gap on any hard-text category.

A training change that moves UTMOS but fails listener preference does not ship. UTMOS is not the
finish line: it is close to chance on clean synthetic speech, and absolute values do not compare
across systems. Only same-language, same-sentence deltas count.

## 7. Open items carried into execution

- The alpha used for decoder averaging was selected on 30 of the 100 test sentences. That is a
  methodological leak and it must be stated wherever those numbers appear.
- Greek and Indonesian packs have pending scores and are not in `docs/releases.md`.
- Dutch male is weaker than Piper by a wide margin (16.2% against 3.8% WER) and the model card
  says so. It stays a known defect, not a silent one.
- The `tiny-tts` five-language artifact plan stays paused at M0, and that pause is recorded in
  `docs/decisions.md`.
