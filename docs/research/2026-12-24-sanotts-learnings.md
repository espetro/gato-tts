# sanoTTS deep inspection: transferable lessons for tiny-tts

2026-12-24. Subject: https://github.com/Ampixa/sanoTTS at commit `fcd425d09fd1239ecc5856f29f1fc1d16d267a19` (0.8.0, committed 2026-12-23). This note is a clean-room transfer analysis: read for ideas and evidence, do not copy training or evaluation code. The repository as a whole is GPL-3.0-or-later; a narrow set of C/mobile inference files is explicitly MIT in `LICENSE.MIT`; the Python package metadata says MIT but `LICENSE.MIT`'s exhaustive file list does not include `pypkg`, so even the Python runtime has a licensing ambiguity that must not be resolved by assumption.

## Verdict

sanoTTS is a high-value reference implementation and measurement culture, not a reproducible training recipe we can adopt directly. Its strongest lesson is architectural: at extreme byte budgets, the output representation matters more than another round of width tuning. Replacing a learned neural waveform decoder with a small acoustic-control predictor plus a parameter-free harmonic-plus-noise synthesizer is how sanoTTS reaches roughly 104k to 110k parameter streaming voices, and even a 26,435-parameter English voice remains intelligible in its own evaluation. That result does not transfer directly to tiny-tts because sanoTTS is phoneme-conditioned and mostly single-voice, while tiny-tts is a multilingual flow/LM-style voice-cloning system. It still sharpens the central byte-budget problem already measured here: the Mimi decoder alone is about 10.3M parameters and cannot fit the ~3 MB shipping headroom.

The second lesson is discipline rather than architecture. sanoTTS treats streaming equivalence, cross-runtime numerical parity, artifact-specific probes, licensing boundaries, and front-end byte accounting as first-class product requirements. Those practices transfer even when the model family does not.

## Verification performed locally

The clone was inspected at `/tmp/sanotts-inspect`. No sanoTTS code was copied into tiny-tts.

| check                        | result                                                                                                                                                                                                                                                                                                                           |
| ---------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| MCU tiny golden test         | PASS. `make -C mcu test-tiny` built and compared the MIT-scoped C tiny runtime against exported fixtures: 8 rows, worst control error 0.000351, worst audio `1-corr` 7.52e-9, max arena 39,424 bytes, single-thread CPU RTF 0.0077.                                                                                              |
| Python espeak-free G2P tests | PASS. `pypkg/tests/test_nano_g2p.py` plus `pypkg/tests/test_nano_g2p_oov_fast.py`: 30 passed in 3.96 s under numpy-only local venv.                                                                                                                                                                                              |
| Repository consistency       | MIXED. The runtime tests are real and strong, but public reproducibility is incomplete. Issue #44 reports four missing tools required by `train_voice_from_piper.py`; issue #43 asking about training on non-Piper data has no answer; issue #5 shows users reproducing only partially and asking for missing reference metrics. |
| External corroboration       | WEAK. Search finds project posts, Reddit/self-promotion, and a Hacker News mirror, but no independent benchmark replication. Treat quality numbers as self-reported until reproduced.                                                                                                                                            |
| French relevance             | CONFIRMED as a live weakness. Issue #46 reports French WER 0.221 and enumerates missing French text normalization and evaluation coverage: liaisons, numbers, dates, currencies, abbreviations, apostrophes and ligatures. This independently validates tiny-tts's verbalizer and hardtext direction.                            |

## What sanoTTS actually is

There are two related but distinct lineages.

### Piper/VITS-distilled piperlite

The published training path starts from a Piper/VITS teacher and splits the problem into three students against the teacher's frozen 192-dimensional latent interface: a duration predictor, a token-context acoustic student predicting the teacher latent, and a decoder student turning that latent into waveform. The stated motivation is the right one: at small scale, do not relearn text-to-acoustics from scratch when a teacher interface already exists.

Important details in the training tooling:

- The acoustic student is contextual: token-level phoneme context is expanded into frame-level features with in-phoneme position and duration information.
- There is a latent discriminator used as a training-only adversarial de-smoothing signal. The motivation is that pure regression to a latent mean over-smooths and loses noise-like speech components.
- The decoder student is commonly teacher-initialized and channel-sliced rather than trained from random scratch. Its tooling contains many artifact-oriented auxiliary losses: quiet-frame excess, click/derivative excess, high-frequency excess, echo-tail correlation, comb/buzz penalties, feature matching and discriminator terms.
- The pipeline includes oracle decomposition: teacher durations versus predicted durations, teacher latent through student decoder, and full-student output. This is how error is attributed instead of hidden inside one end-to-end score.
- `docs/distilling-kokoro.md` says decoder architecture search at that budget was mostly a dead end once the representation was fixed, warns against long decoder-only polish after joint training, and emphasizes that lineage/initialization beats width increases from scratch.

### Nano and tiny harmonic-plus-noise voices

The newer nano line predicts mel-like acoustic information and then renders through a harmonic-plus-noise DSP synthesizer rather than a large neural vocoder. The tiny voice architecture is even clearer: a very small phoneme encoder and frame network directly predict pitch, voicing, 40 harmonic bands and 24 noise bands. The synth itself is parameter-free DSP. The QR demo is mostly a stunt, but the scaling curve is informative.

Self-reported numbers on 200 unseen English sentences, using Qwen3-ASR for WER and UTMOS22 for naturalness:

| model        | parameters |         stored size |    WER | UTMOS22 |
| ------------ | ---------: | ------------------: | -----: | ------: |
| en-hfc-nano  |    110,143 | about 203 KB q8/f16 |  3.89% |    4.19 |
| en-hfc-26k   |     26,435 |         53.3 KB f16 |  4.23% |    3.69 |
| 9k baseline  |      8,979 |         18.3 KB f16 |  6.09% |    2.92 |
| 9k in one QR |      8,979 |         2,795 bytes | 11.04% |    2.46 |

The trend matters more than the absolute values: intelligibility degrades slowly while naturalness degrades faster. That is exactly the tradeoff tiny-tts should expect when moving quality work out of a neural decoder and into a constrained parametric synthesizer.

### Text frontend is not part of the tiny number

sanoTTS is unusually honest that espeak-ng text-to-phoneme data is larger than the voice. Its README says the browser espeak data is about 11.6 MB, over 200 times the QR voice. This matters for tiny-tts byte accounting: acoustic model, codec/decoder, frontend, tokenizer/verbalizer and runtime must be separate budget lines. A claim about a tiny voice that excludes the text frontend is not a shipping claim.

The repo also contains a more interesting frontend result. The default English nano frontend is no longer espeak in the Python package: it uses misaki's Apache-2.0 dictionaries plus a 96,511-parameter numpy-only BART for out-of-vocabulary words. Engine comments claim 82.1% exact-sequence agreement with real misaki, token error rate 0.30%, a 10x faster cold start, and paired audio-quality confidence intervals crossing zero. The measurement/evidence files those comments cite are absent from the public mirror, so treat the numbers as unverified; the local unit tests do pass. The design lesson is still important: dictionary-first lookup plus a small neural OOV fallback can replace a large copyleft or dependency-heavy frontend. Caveat: the precomputed OOV word table is CC BY-SA 4.0 and is not admissible in tiny-tts's shipping chain; the small model and dictionaries are Apache-2.0 according to the bundled notice, but any reuse would need a separate license audit.

## Transferable lessons, ranked

### 1. Output representation dominates the byte budget

tiny-tts currently treats decoder compression as a learned-codec compression problem: the Qwen3 decoder probe's xs preset is 3.27M parameters, about 1.63 MB raw int4 before runtime and frontend, and the stock Mimi decoder is about 10.3M parameters. sanoTTS shows a different point in the design space: use the network to predict a compact acoustic control representation and make the final waveform renderer parameter-free DSP.

This is not evidence that harmonic-plus-noise is the right answer for tiny-tts. It is evidence that representation choice can be worth orders of magnitude more parameters than incremental neural decoder pruning. The correct response is a small comparison lane, not a rewrite.

P0 action: add a decoder-representation probe alongside the existing Qwen3-code neural decoder probe. Compare at least (a) the current xs neural iSTFT decoder, (b) a clean-room harmonic-plus-noise/control-synth decoder, and (c) any already-planned distilled codec decoder. Gate on ASR transparency, artifact probes, UTMOS/SCOREQ as alarms only, streaming equivalence, packed bytes, CPU/WASM cost, and multilingual voice conditioning. Do not copy sanoTTS DSP or training code; implement from first principles or use only files whose license scope is independently confirmed.

### 2. Distill against a teacher interface, not end-to-end whenever possible

sanoTTS's central training move is to preserve a teacher latent interface and train modular students against it. tiny-tts's existing teacher-cache latent distillation plan is the analogous move for Pocket/Mimi and is strengthened by this evidence. The modular split also suggests a measurement pattern tiny-tts should adopt even if the architecture remains end-to-end: oracle interventions that substitute teacher durations, teacher latents, teacher decoder output, or frozen decoder internals to attribute error.

P0 action: when the student-shape decision is made, require an oracle-ablation matrix rather than only end-to-end WER. At minimum: stock teacher output, student acoustic into teacher decode, teacher acoustic into student decoder, and full student. The exact rows depend on the architecture, but the error-attribution discipline should not.

### 3. Teacher initialization and lineage beat random small-scale training

The sanoTTS docs repeatedly find that teacher-initialized or teacher-sliced students outperform wider random-init students. This directly supports tiny-tts's existing `shrink_checkpoint`/width-distillation direction and argues against spending quota on random-init narrow students except as controls.

P0 action: any width-reduction experiment must include the warm-started shrink path as the primary arm. Random init is a control, not a candidate.

### 4. Data allocation should be component-specific

The piperlite recipe separates what the acoustic/text model needs from what the decoder needs. Text/phoneme diversity matters for the acoustic student; acoustic and phonetic breadth matters for the decoder; they are not the same dataset. tiny-tts should apply this to corpus scale-up: do not assume one shard shape optimally serves the flow model, decoder, alignment, and eval lanes.

P1 action: when scaled shards are designed, record intended consumers per clip: acoustic/text training, decoder/vocoder training, forced alignment, or held-out evaluation. This also prevents accidental leakage between training and eval.

### 5. Streaming is a construction contract, not a postprocess

The sanoTTS runtime is designed so chunked output concatenates to batch output within float rounding. It uses explicit halo/context handling, counter-based deterministic noise, stateful streaming objects, and golden vectors across implementations. The tiny test verifies exact durations, bounded control error, audio correlation, memory arena size, and negative cases.

tiny-tts already cares about runtime parity, but sanoTTS raises the bar.

P0 action: make whole-versus-stream equality a hard runtime gate for every candidate decoder and student. Golden vectors should cover multiple chunk sizes, first-audio latency, NaN/Inf rejection, wrong-version blobs, stale shapes, and digest mismatch. Report memory arena or peak RSS as a first-class output.

### 6. Quantization must match deployment arithmetic and nonlinearities need semantic gates

sanoTTS's QAT notes are unusually specific: per-output-channel symmetric weights, runtime-faithful activation scaling, exact rounding mode, depthwise exceptions, and straight-through estimation. They also found that int8 activation error near nonlinear duration exponentials can flip frame boundaries, so waveform correlation can look acceptable while durations and intelligibility move.

P0 action: tiny-tts QAT should not be scored only by waveform or latent distance. Measure token/duration boundary stability, WER/CER on hardtext, artifact probes, and output diversity. Distinguish weight quantization error, activation quantization error, and runtime fast-math error. For every quantized artifact, compare against fixed-reference or teacher-aligned intermediates so one-frame shifts cannot hide inside a waveform metric.

### 7. Scalar MOS/WER is not enough for artifact classes

sanoTTS's decoder training and docs treat buzz, clicks, silence noise, echo tails, high-frequency excess and phase artifacts as separate measurable defects. That aligns with tiny-tts's existing conclusion that MOS predictors are coarse alarms, not preference judges.

P1 action: add artifact-specific probes before naturalness tuning: silence noise, sibilance/hiss, metallic tail, echo, buzz/comb, click/derivative excess, and high-band excess. These probes can be detectors rather than rankers, but each must be calibrated against a small human or verifier-labelled registry before becoming a gate.

### 8. Evaluation contamination control should be file-based and adversarial

sanoTTS uses sealed textsets as files, overlap checking by normalized text, pre-registered gates, and explicit warnings that campaign decisions must not read sealed numbers. The public mirror is incomplete, but the discipline is sound and closely matches tiny-tts's hard rules.

P0 action: implement a tiny-tts eval-seal checker that hashes suite text, normalizes it, and rejects training manifests or generation corpora with overlap. Include synthetic teacher text, not only raw corpus text. This is especially important once podcast/film/music/archive lanes are used with STT because near-duplicates and repeated meme/dialogue lines are common.

### 9. Frontend quality and licensing are part of model quality

sanoTTS demonstrates two opposing frontend lessons. First, espeak-ng can dominate byte size and licensing. Second, correct linguistic normalization is not optional: the French issue is exactly the class of failure tiny-tts already measured for numbers and symbols. The English espeak-free lexicon path shows that a permissive dictionary plus tiny neural OOV fallback is a viable design pattern, but only for languages with suitable data.

P1 action: keep the verbalizer as a shipping component, not a preprocessing convenience. Budget it separately, test it as a component, and measure end-to-end deltas on hardtext. Do not adopt espeak-ng or CC BY-SA OOV tables in the shipping chain. If a phoneme frontend is ever reconsidered, require per-language license-clean dictionaries and OOV behavior before comparing acoustic quality.

### 10. Provenance must include generation parameters and teacher identity

sanoTTS's own docs admit that missing teacher version/voice/speed records make later comparisons unreliable. tiny-tts is about to generate large teacher corpora, so this is directly relevant.

P0 action: every synthetic corpus manifest must record teacher model id, weights revision/hash, voice/prompt id, decoding parameters, text source hash, verbalizer version, sample rate, and generation date. The provenance register should link to those manifests. Without this, later student-teacher gap analysis is not interpretable.

## What not to import uncritically

- The public mirror is incomplete. `train_voice_from_piper.py` references missing tools, the nano training path is not public, several cited evidence files are absent, and external users report partial reproduction quality gaps.
- Published quality claims are self-reported and often self-hosted. There is no strong independent benchmark replication found in search.
- The QR result is a compression demonstration, not a practical quality target. Its 11.04% WER and 2.46 UTMOS are not acceptable for tiny-tts assistant use.
- sanoTTS voices are phoneme-conditioned and primarily fixed-voice. They do not solve multilingual voice cloning, flow matching, codec preservation, or speaker conditioning.
- The Python package licensing is ambiguous despite MIT metadata because the exhaustive MIT scope omits `pypkg`. Treat all implementation reuse as blocked pending a file-level legal audit. The safer course is clean-room implementation of ideas.
- Even apparently useful frontend assets can be inadmissible: the OOV word table is CC BY-SA 4.0, which tiny-tts policy excludes from the shipping chain.

## Concrete tiny-tts actionables

| priority | action                                                                                                                                                                      | why                                                                                   |
| -------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------- |
| P0       | Add a decoder-representation comparison probe: current neural codec/iSTFT student versus clean-room harmonic-plus-noise or similarly parameter-light control-synth decoder. | sanoTTS's strongest evidence says representation choice can dominate parameter count. |
| P0       | Add whole-versus-stream parity, multi-chunk golden vectors, blob versioning/digest negative tests, and memory reporting to runtime gates.                                   | Directly transfers independent of model family.                                       |
| P0       | Add an eval-seal contamination checker over normalized text, including synthetic teacher text.                                                                              | Needed before media-scale dataset ingestion.                                          |
| P0       | Extend QAT evaluation beyond waveform/latent error to hardtext WER/CER, token boundary stability, artifact probes, and output diversity.                                    | sanoTTS's duration/int8 failure mode is a concrete warning.                           |
| P0       | Require oracle-ablation error attribution in the student-shape decision.                                                                                                    | Prevents end-to-end scores from hiding which component fails.                         |
| P1       | Build artifact-specific detectors for buzz, clicks, silence noise, echo, sibilance, metallic tail and high-band excess.                                                     | Scalar MOS/WER cannot see the defects that small decoders create.                     |
| P1       | Split byte budgets into acoustic model, decoder, codec tables, tokenizer/verbalizer/G2P, runtime and runtime memory.                                                        | sanoTTS shows the frontend can dwarf the voice.                                       |
| P1       | Record complete teacher-generation parameters in synthetic corpus manifests.                                                                                                | Needed for reproducibility and student-teacher gap interpretation.                    |
| P1       | Track sanoTTS issues #43, #44 and #46 and any publication of the nano training path.                                                                                       | If the missing tools or paper appear, reassess evidence quality.                      |

## Bottom line for tiny-tts

sanoTTS does not invalidate the current tiny-tts plan. It strengthens three existing directions and adds one missing one.

It strengthens teacher-cache latent distillation over scratch small-model training, warm-started width reduction over random narrow training, and strict runtime/evaluation discipline as product features rather than hygiene.

The missing direction is decoder representation. tiny-tts should not spend all decoder effort shrinking neural codec decoders without testing whether a much smaller acoustic-control plus DSP renderer can meet multilingual assistant quality. That probe is now P0 because it can change the shipping architecture, not because sanoTTS's exact implementation should be copied.
