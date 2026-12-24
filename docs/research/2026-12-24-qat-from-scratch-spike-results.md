# QAT-from-scratch spike results: Gates 1 and 2 on MPS

Date: 2026-12-24. Executes Gates 1 and 2 of `2026-12-23-qat-from-scratch-proof.md`.
Code: `training/qat_spike.py` (committed with this doc). Raw runs: `docs/research/spike/*.json`.

**Headline: the spike answers the question it was built for, and the answer is "from-scratch is not the
problem, but the quantization scope is."** Muon under QAT is well-behaved (Gate 1), from-scratch int4
matches 20%-warmup int4 within seed noise (Gate 2, arm B vs arm A), and the only arm that clearly loses
is the one that quantizes the adaLN modulation path. The TerDiT remedy did not rescue that arm, so the
mechanism in our model is not the one TerDiT fixed.

## 1. What was actually measured

The flow head under test is the **real fork `SimpleMLPAdaLN`** (`pocket_tts/modules/mlp.py`), not a
stand-in, because the question was whether TerDiT's failure shape exists in *our* architecture. Config:
dim 512, depth 6, num_time_conds 2, matching the LSD head shape the fork builds.

- **Fake-quant**: weight-only, symmetric per-output-row int4, scale from the row's max abs value, full
  STE (no scale backprop). This is the format `training/sizecheck.py` uses for the packed-int4 target.
  Verified active: 15.2% mean relative weight error, 3.8% relative change in model output at init.
- **Keep-list scopes** (what stays fp):
  - `body` = input projection + final output head + adaLN modulation path protected; transformer/MLP
    bodies quantized. This is the BitTTS-style "protect the front-ends" configuration.
  - `all` = nothing protected, so the adaLN path is quantized too.
- **Task**: a deterministic teacher (fixed linear map of conditioning and the noisy point), with a fresh
  train split every epoch (50 steps) and a held-out split from the same teacher. This measures
  generalization, not memorization of one fixed batch. Held-out loss tracks training loss, so the probe
  is a real learning task.
- **Optimizer**: the fork's own Muon (`training/modules/muon.py`), Muon on 2D weights and AdamW on the
  rest, matching the fork's grouping.
- **Venue**: M4 MacBook Air, MPS, torch 2.9.1, 3 seeds (0, 1, 2), 400 steps per arm.

Arm parity was verified before trusting any numbers: the warmup arm's loss is **bit-identical to the fp
arm** before the switch point, and the int4 scratch arm differs from step 0. (Two bugs were found and
fixed during this work: a warmup switch that was a silent no-op, and a quantizer that consumed RNG and
so changed weight initialization between arms. Both are recorded in §6.)

## 2. Gate 1: is Muon under QAT well-behaved? (the unstudied interaction)

Pre-registered read: "if Muon+fake-quant update norms collapse or spike versus Muon-fp while
AdamW+fake-quant is well-behaved, Muon is the problem, independent of schedule."

| arm | train final | held-out | update norm mean | grad norm mean | steps/s |
|---|---|---|---|---|---|
| muon-fp | 0.0076 | 0.0549 | 2.607 | 2.096e-01 | 2.6 |
| muon-int4 | 0.0314 | 0.1409 | 2.662 | 1.019e-01 | 2.4 |
| adamw-fp | 0.1230 | 0.2022 | 1.832e-01 | 1.193e+00 | 3.2 |
| adamw-int4 | 0.1486 | 0.2318 | 1.829e-01 | 1.033e+00 | 3.3 |

**Verdict: REFUTED for the failure mode I feared. Muon-under-QAT does not collapse or spike.** Muon's
update norms are essentially unchanged between fp and int4 (2.607 → 2.662, a 2% shift), and its
held-out loss (0.1409) is *better* than AdamW-under-int4 (0.2318) by a wide margin. Gradient norms are
also stable (2.10e-01 → 1.02e-01, i.e. smaller but not collapsed).

The interesting finding is that **Muon is materially better than AdamW on this task under int4**
(held-out 0.141 vs 0.232, a 39% reduction in loss). Orthogonalizing the momentum appears to act as a
useful regularizer against quantization noise rather than being destabilized by it. That was not a
prediction of mine; it is a measurement, and it argues for keeping Muon in any QAT recipe.

Caveat: this is the flow head alone at one width on a synthetic task. It is evidence about the
*interaction*, not about end-to-end TTS quality.

## 3. Gate 2: from-scratch vs warmup, and the mechanism

Pre-registered reads (from the proof doc):
- B tracks A within noise → from-scratch is fine, skip the warmup machinery.
- B stalls/diverges early AND adaLN/flow-head activation RMS balloons → confirms the TerDiT mechanism;
  apply the RMSNorm fix before concluding anything about schedules.
- B stalls WITHOUT activation blowup → genuine optimization difficulty, evidence for warmup.

| arm | train final | held-out (mean ± sd over 3 seeds) | steps to train loss 0.05 | adaLN out RMS |
|---|---|---|---|---|
| armC fp-only | 0.0077 | 0.0544 ± 0.0007 | 175 | 2.13-2.41 |
| armA int4, 20% fp warmup, `body` | 0.0317 | 0.1494 ± 0.0041 | 225-275 | 2.83-3.10 |
| armB int4 from scratch, `body` | 0.0309 | **0.1369 ± 0.0045** | 225-275 | 2.33-2.81 |
| armB int4 from scratch, `all` | 0.0842 | 0.2160 ± 0.0006 | never reached | 2.94-3.14 (max 14.9) |
| armB int4 from scratch, `all` + TerDiT RMSNorm | 0.0880 | 0.2122 ± 0.0008 | never reached | 3.29-4.07 (max 38.7) |

**Read 1: from-scratch is NOT worse than warmup.** Arm B (from scratch) held-out 0.1369 ± 0.0045 vs arm
A (20% warmup) 0.1494 ± 0.0041. B is nominally *better*, by 8%, with seed sd of ~0.004 on both — so the
difference is within roughly 2-3 seed-sigma and the honest reading is **"from-scratch is at least as good
as warmup here"**, not "from-scratch is better". Steps-to-target is identical (225-275 for both). There is
no evidence of a stall in arm B.

**Read 2: the adaLN mechanism is NOT what distinguishes the arms.** The arms that lose badly are the
`all` scope arms, and the RMSNorm remedy did not rescue them (0.2160 → 0.2122, and the fix made the
activation RMS *worse*, max 14.9 → 38.7). So the TerDiT activation-inflation story does not transfer to
our flow head: our adaLN path is not the thing that breaks. Note also that the `all` scope arms are
still *not stalling* — they reach 0.08 train loss and simply plateau higher, i.e. they are a
capacity/precision-allocation problem, not an optimization failure.

This is the most decision-relevant finding: **the keep-list does the work, not the schedule.** Protecting
the adaLN modulation path and the front-ends (`body`) is what matters. Quantizing everything (`all`)
costs ~58% more held-out loss regardless of schedule, and the TerDiT RMSNorm does not buy it back.

**Read 3: the warmup machinery can be skipped.** Since from-scratch matches warmup, the simplest
schedule is available to us: quantize from step 0, no warmup phase, no switch point, no extra
hyperparameters. This is the opposite of the recommendation in the earlier assessment doc, and it is
the result of measurement rather than of literature reading.

## 4. What this does NOT settle

Stated plainly, because the spike is easy to over-read:

1. **This is the flow head only.** The deployment artifact is the whole transformer + head; the backbone
   (the bulk of the parameters) is not in this probe. QAT behavior on the backbone is untested.
2. **Synthetic task, not speech.** A deterministic linear teacher exercises optimization and
   generalization; it does not exercise text conditioning, voice, or the mimi latent geometry. A model
   that optimizes a linear teacher well may behave differently on real audio.
3. **One width, one depth, one int4 group format.** No sweep over model size. The Rybakov result
   ("the larger the model, the easier to quantize") means small models may be *more* fragile, and our
   6M target is smaller than the 512-wide head tested here.
4. **Loss, not quality.** No WER, no MOS, no audio. Quality claims come only from `eval/ttseval` (rule 1).
5. **Gate 0 is still open.** We still have no trained width-256 int4 checkpoint to measure the actual PTQ
   tax. If PTQ is near-lossless at int4 on a real checkpoint, the whole QAT question closes regardless of
   what the spike says.

## 5. Recommended next steps, in order

1. **Build the keep-list properly and make it the default.** The `body` scope is the working
   configuration. Its protection set is: input projection, final output head, adaLN modulation path.
   This is the actionable output of the spike, and it is independent of the schedule question.
2. **Implement the fake-quant as a real, reusable module** (not spike-only): a `FakeQuantLinear` that
   matches `training/sizecheck.py` byte-for-byte, plus the parity test that `pack(fake_quant(w)) == pack(w)`.
   This remains the blocking precondition from the earlier doc, and the spike's `body` scope is the
   configuration it should protect.
3. **Re-run this spike with the backbone included**, at width 256 (our real target), to test read 1 on
   the parameter bulk that actually ships.
4. **Gate 0 on a real checkpoint** as soon as the es pilot lands, before investing further in QAT.

## 6. Methodology notes and bugs found

Recorded because they invalidate earlier draft numbers if anyone compares them:

- The first Gate 2 run reported arm A and arm B with *identical* loss curves. Cause: the warmup switch
  called a replace function that skipped already-replaced modules, so it was a silent no-op and both arms
  were int4 from step 0. Fixed by installing a toggleable `FakeQuantLinear` up front.
- A second bug: the original quantizer cloned weights, consuming RNG and giving each arm a different
  weight initialization. Fixed by sharing the parameter. Arm parity (warmup == fp before the switch) is
  now asserted by construction and was verified explicitly.
- The first version used a fixed batch, making it a memorization probe; it was replaced with
  epoch-resampled train batches and a held-out split before any conclusion was drawn from it.
- The `adaln_fix` arm's `ada_mod_rms` of exactly 1.0 is expected: the fork's `RMSNorm` normalizes to
  unit RMS by construction. It was verified as working (unpatched 2.14 → patched 1.00).

## 7. Files

- `training/qat_spike.py` — the spike (fake-quant, scopes, adaLN probe and fix, arms, gates).
- `docs/research/spike/qat-gate1-mps.json`, `qat-gate1-mps-s1.json` — Gate 1 raw.
- `docs/research/spike/qat-gate2-mps-s{0,1,2}.json` — Gate 2 raw, 3 seeds.

Reproduce: `.venv/bin/python -m training.qat_spike --device mps --gate 2 --steps 400 --dim 512 --depth 6 --frames 2048 --seed 0 --out docs/research/spike/qat-gate2-mps-s0.json`
