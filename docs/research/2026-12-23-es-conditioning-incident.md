# es v3 conditioning-destruction incident: root cause and fix

> **Superseded in part, 2026-12-25.** The learning rate never reached the optimizer on our step path, so the lr A/B below compared two identical runs at Muon 0.02. "lr does not matter" and "corpus scale is the binding constraint" do not follow from it. See `2026-12-25-optimizer-contract-incident.md`.

2026-12-23. The first valid es training run (v3, 320-clip shard, 3000 steps, Kaggle T4)
produced fluent Spanish phonotactics with wrong content even on plain prose
(readout matrix v5: trained raw 0.968, stock 0.483, kitten-nano 0.105 WER).
This document is the root-cause analysis and the fix validation design.
It is distinct from the void-training incident (zero encoder weights), which
v3 fixed: this failure is real training, healthy loss descent, dead text conditioning.

## Evidence chain (all measurements reproducible locally)

1. **Harness/whisper/inference eliminated**: stock pocket through the identical
   eval inference path transcribes the ear-check sentences verbatim.
2. **Data pipeline eliminated**: post-cut audio transcribes (whisper) to the
   exact text tokens the loader trains on; alignment monotonic, 90% coverage,
   320/320 exact file pairing, semantic transcript pairing verified.
3. **Codec eliminated**: exported mimi decoder bit-identical to stock; the only
   delta is the benign encoder transplant (zero in the released twin by design).
4. **Memorization failure**: 3000 steps x batch ~64 over 320 clips = ~600 epochs,
   yet the trained model cannot reproduce training transcripts verbatim even
   with a voice prompt that IS the true acoustic prefix of the target (at most
   the first word matches — explainable by pure acoustic continuation).
5. **Text-noise behavior**: same input text twice gives different outputs;
   garbage text ("aaaa...") yields fluent plausible speech. Output content is
   sampling-driven, not text-driven.
6. **Destruction was early**: wrong content already at step 500 of 3000.
7. **The decisive measurement — permutation-loss delta** (loss on real batches
   with correct text vs batch-permuted wrong text, trained configuration, fixed noise):

   | model | correct | permuted | delta |
   |-------|---------|----------|-------|
   | stock (control) | 0.3627 | 0.5489 | +0.186 (51%) |
   | es v3 trained   | 0.0482 | 0.0570 | +0.009 (18%, tiny absolute) |

   The pretrained model uses text strongly; fine-tuning nearly zeroed text's
   contribution to the training loss itself. This isolates the defect to the
   training process — no inference-path confounds.

## Mechanism

Compound failure, three mutually reinforcing causes:

1. **Continuation shortcut**: upstream's aligned-cut loader takes the voice
   prompt from the SAME utterance (audio before the cut). The prompt is the
   true acoustic prefix of the target. On a small shard the model minimizes
   loss by memorizing prompt-conditioned continuations; text is redundant for
   loss reduction, so gradient pressure maintaining text-reading vanishes.
2. **Memorizable scale**: 320 clips x 600 epochs is memorization territory.
   Random prompt-target pairing never occurs, so there is no pressure forcing
   text to carry content.
3. **Aggressive optimization**: muon_lr 5e-4 constant (upstream finetune.yaml
   recipe, intended for large data) overwrites the delicate pretrained
   text-conditioning within the first few hundred steps. Transformer weights
   drifted 56% of their mean magnitude; the text embedding barely moved (2.5%).

At inference the voice prompt is not the continuation of anything, so nothing
retrieves the memorized content — output is fluent acoustically-driven noise.

## Fix under validation (A/B, 250-step local probes on MPS)

- **Control arm**: upstream continuation prompts, bf16 batch-4, 8 clips x5.
- **Fix arm**: cross-utterance voice prompts (training/xutt.py): prompt from a
  DIFFERENT utterance of the same speaker, resampled every epoch. Pairing
  randomization makes text the only stable content signal; matches deployment,
  where cloning prompt and requested text are unrelated.

Success metrics (the shift-left gates this incident motivates):
1. permutation-loss delta stays healthy (reference: stock +0.186) instead of
   collapsing (control prediction: collapse replicates locally by step ~250);
2. post-probe synthesis of training transcripts with mismatched voice prompts
   transcribes to the correct content (dual-ASR).

## Lessons / adopted gates

- The permutation-loss measurement is THE conditioning gate: minutes on CPU/MPS,
  catches destruction at construction scale. Productionize as
  ops/probe_conditioning.py per docs/research/2026-12-23-shift-left-testing-inventory.md
  (Q5 row "voice-prompt leakage / conditioning destruction").
- Overfit-one-batch alone CANNOT detect this class (text-ignoring memorization
  fits fine) — the inventory predicted this; confirmed experimentally here.
- 320 clips at 600 epochs is not a proof of finetuning quality, only of plumbing.
  Proof-scale quality claims need enough data that memorization cannot substitute
  for reading, or explicit anti-shortcut measures (cross-utterance prompts).
- The fanless Air swaps to death at fp32 batch-8 with inference processes resident:
  heavy training runs serialize through flock/coordinate, bf16 batch-4 is the
  proven fit envelope (docs/research/2026-12-23-mps-training-measurements.md).


## Update: cross-utterance negative result and the real leak (same day, later)

A/B 250-step local probes (bf16 batch-4, 8-clip shard), measured with the
permutation-loss gate at each checkpoint:

- control (upstream continuation prompts): ratio 0.22 FAIL; delta collapses
  +0.17 (stock) -> +0.028 by step 50, ~0.004 by step 150; correct-text loss
  reaches 0.001 at step 250 — near-perfect memorization with zero text use.
- fix (cross-utterance donor prompts, verified active): ratio 0.22 FAIL,
  trajectory statistically identical.

Negative result: the continuation shortcut is NOT the operative cause. The
real leak is teacher forcing itself: the input sequence carries the stitch
(the first 2.9 s of the target audio) plus every preceding target frame, so
on a memorized clip the model recognizes WHICH clip it is decoding from the
target's own acoustic prefix and recalls the continuation — text is redundant
regardless of voice-prompt provenance. At inference no target audio exists,
nothing retrieves the memorized content, and the never-reinforced text
pathway produces fluent noise.

Implication: small-shard probes cannot validate data-side fixes (memorization
is trivial at 8 clips). The operative variable is epochs of exposure: es v3
was ~600 epochs over 320 clips. The decisive follow-up measures conditioning
survival at 320-clip scale with bounded exposure (~4 epochs); if it survives,
the production answer is data scale plus an epoch budget, not a loader change.
The cross-utterance loader (training/xutt.py) stays behind its opt-in: it is
not a fix, but removing the shortcut is independently correct for deployment
distribution match and may matter once memorization pressure is controlled.


## Update 2: lever-space closure and adaptation-value readout (same day, evening)

The regenerated e320 artifact reproduced the gate result exactly (ratio 0.78,
delta +0.138 vs +0.138 original — the mechanism validation is robust across
torch versions and machine restarts). The full lever-space scan at 320-clip scale:

| run | epochs | muon_lr | gate ratio | behavior |
|-----|--------|---------|-----------|----------|
| e320 | ~4 | 5e-4 | 0.78 | correct content, light adaptation |
| e1000 | ~12.5 | 5e-4 | 0.51 | garbled morphology |
| e1000lowlr | ~12.5 | 5e-5 | 0.51 | garbled morphology, identical |

Negative result: lr does not rescue conditioning at fixed exposure — the
memorization budget is data-scale-bound and lr-independent in this range.
The (lr x epochs) lever space collapses to one dominant axis: epochs of
exposure. Corpus scale is the binding constraint; no cheap lever substitutes.

Adaptation value, hardtext-es matrix (whisper-large-v3, harness-measured):

- stock 0.393 vs e320 0.453 mean WER. Fine-tune degradation concentrates in
  format-heavy categories (homographs 0.00->0.38, punctuation 0.10->0.40,
  ordinals 0.46->0.69) with small wins in spoken-number categories
  (phones 0.85->0.62). Longform essentially perfect for both (0.00/0.04).
- Interpretation: distribution narrowing toward audiobook prose. Sound
  pipeline, pointless objective at 320 clips of literary MLS.

Milestone implication: the es/fr pipeline proof is COMPLETE — mechanism
understood, gate banked, correct fine-tunes produced on demand. Quality
adaptation is a separate milestone whose first requirement is corpus scale
and diversity; scale-up quota should go to genuinely larger corpora, not
bigger versions of the same narrow shard.

Artifacts preserved outside /tmp: ~/.cache/tiny-tts/proof-artifacts/
(e320-es-4ep.safetensors the reference correct fine-tune,
e1000lowlr-es-12.5ep.safetensors the degraded-regime contrast).
