# QAT from step 0: correcting the record and how we would prove it for tiny-tts

Date: 2026-12-23. Follow-up to `2026-12-23-qat-first-training-assessment.md`. Direct answer to:
"'QAT from step 0 is unproven even in the literature' — does unproven mean it won't work? If not, assess how
we can prove it."

No. "Unproven" did not mean it will not work, and the earlier wording was wrong in a more specific way
than that. Correcting it before any experiment is designed on top of it.

## 1. Correction: three distinct claims were collapsed into one

| # | Claim | Verdict after re-checking primary sources |
|---|---|---|
| C1 | "QAT from random initialization works" (feasibility) | **PROVEN, and not close.** [BitNet b1.58](https://arxiv.org/abs/2402.17764) trains from scratch at 1.58-bit and matches FP16 LLaMA at equal size/tokens from 3B. [TerDiT](https://arxiv.org/abs/2405.14854) trains ternary diffusion transformers from scratch (600M-4.2B) with competitive FID. [Rybakov et al., 2-bit Conformer](https://arxiv.org/abs/2305.16619) trains 2-bit ASR from scratch to near-lossless WER on a 10M model. From-scratch QAT is established practice, not a bet. |
| C2 | "QAT from step 0 beats fp-train → PTQ" | **Strongly supported at low bit widths.** Rybakov §1 and TerDiT both note PTQ fails at ternary/2-bit; the from-scratch-QAT papers exist precisely because PTQ collapses below ~4 bits. Whether the gap is real *at int4 with per-row groups at 6M* is exactly our open measurement (§3 Gate 0). |
| C3 | "QAT from step 0 beats fp-warmup → QAT-switch at equal total compute" (the only claim the original doc's Arm A vs Arm B tested) | **Genuinely unsettled and mixed.** This is the narrow claim that was actually unsupported, and it is the one my "from-scratch is unproven" phrasing should have named. |

The original assessment argued C1/C2 were the bet and recommended Arm B (from step 0) only after Arm A
(warmup) proved value. That ordering was backwards for our situation: C1 and C2 are the well-evidenced
claims, and C3 (the schedule comparison) is the open one. The evidence that does bear directly on C3:

- **Against from-scratch (the strongest controlled result):** [Nielsen, Schneider-Kamp & Galke, *Continual
  Quantization-Aware Pre-Training*, ACL Findings 2025](https://aclanthology.org/2025.findings-acl.694/)
  ([arXiv 2502.11895](https://arxiv.org/abs/2502.11895)). OLMo-1B, 10K steps, 11 downstream tasks,
  equal data and steps in every arm. All three warmup-then-switch arms (switch at 2K/4K/6K of 10K steps)
  beat full 1.58-bit-from-scratch on average downstream accuracy; the earliest switch (2K, i.e. 20%
  warmup) was best. This is the paper my "warmup is the supported recipe" claim was implicitly leaning on,
  and it is real and directly on point for C3. Caveats: 1B LLM (not 6M audio), ternary (not int4), AdamW
  (not Muon), and the authors themselves flag the downstream margins as small and of unclear statistical
  significance.
- **For from-scratch being competitive or better:** [Fasoli et al., *4-bit Quantization of LSTM-Based
  Speech Recognition Models*, Interspeech 2021](https://www.isca-archive.org/interspeech_2021/fasoli21_interspeech.html)
  — the closest domain analogue to us (speech, int4, small models). Their finding cuts both ways and is the
  most useful single data point for our design: on the **small** model (DBLSTM-HMM-300) QAT-from-scratch
  "with significantly longer training time may achieve marginally better results" than fine-tune-QAT, but
  fine-tune-QAT reached a good WER in **half the training time**; on the **large** model (2000) and RNN-T,
  fine-tune-QAT strictly won on both quality and time. Read for C3: from-scratch is not worse in final
  quality when given enough steps, but warm-start dominates on *compute-to-a-given-quality*, and the
  advantage of warm-start grows with model size.
- **Mechanism (why early training is the risky phase, stated precisely):** it is not "quantization noise
  swamps gradients," which was my earlier hand-wave and is not what the sources say. The documented
  failure is **activation-scale blowup through unnormalized conditioning paths**: [TerDiT §C](https://arxiv.org/abs/2405.14854)
  found from-scratch ternary DiT training barely converged until they added an RMSNorm after the adaLN
  modulation MLP, whose unnormalized output the ternary linear layers inflated. Separately,
  [Nagel et al., *Overcoming Oscillations in QAT*, ICML 2022](https://arxiv.org/abs/2203.11086) documents
  low-bit (≤4-bit) weight oscillation between adjacent grid points under STE, worst in efficient/small
  networks — a real instability, but a *throughout-training* one, not specific to step 0.

So the honest statement replacing the original: **from-scratch QAT works (C1 proven); whether it is the
best use of a fixed step budget versus a short fp warmup (C3) is unsettled and leans toward warmup on the
one controlled study, with the closest speech-domain study showing from-scratch is quality-competitive but
compute-inefficient.** Nothing in the literature says it will fail for us.

## 2. The specific risk in *our* model is now nameable, not generic

The fork's flow head uses exactly the structure TerDiT showed breaks under from-scratch low-bit training:
`adaLN_modulation = Sequential(SiLU(), Linear(channels, 3*channels))` with no normalization, in
`pocket_tts/modules/mlp.py` (fork at `~/.cache/tiny-tts/pocket-tts-fork`). The TerDiT failure was not
"QAT is hard early"; it was "unnormalized adaLN + low-bit linear layers inflates activations and stalls
convergence, fixed by one RMSNorm." This is a concrete, checkable prediction about our architecture, and
it makes the from-scratch question a *mechanism* question we can instrument rather than a vibe:

- If from-scratch QAT stalls in our model, the first thing to inspect is the adaLN output scale
  (`shift_mlp/scale_mlp/gate_mlp` magnitudes) and the flow-head activation RMS, not the optimizer.
- The countermeasure is architectural (add RMSNorm after the adaLN modulation MLP) and cheap, not "give up
  and warm up." This is worth testing *because* it is the documented fix for our exact failure shape.

A second, separate concern the original doc raised stands and is untouched by the from-scratch literature:
**Muon orthogonalizing STE gradients is unstudied.** Every from-scratch-QAT paper above uses AdamW/SGD.
Muon (Newton-Schulz on momentum) acting on the straight-through gradient of a piecewise-constant forward
has no published behavior. This is independent of the step-0 question — it applies equally to warmup-QAT —
and it is the cheapest thing to probe (§3 Gate 1).

## 3. How we prove it: a staged experiment with explicit falsifiers

Design principle: each stage either kills the idea cheaply or buys the information the next stage needs.
Nothing here trains "for real" until the gates pass. All quality evaluation goes through `eval/ttseval`
(AGENTS.md rule 1: nothing grades itself); numbers below are *pre-registered thresholds*, not results.

**Gate 0 — does the int4 PTQ tax even exist here? (precondition, ~free, no training)**
The original doc already had this right, and it is still first: if packed-int4 PTQ of a trained width-256
checkpoint is near-lossless through ttseval, the entire QAT question closes and C3 is moot.
*Caveat found while writing this:* we do not yet have a trained width-256 int4 checkpoint to gate on — the
packed-int4 path today is a **size-accounting formula** (`training/sizecheck.py`: symmetric per-output-row,
two-per-byte, fp16 scales, int8 embedding) plus a random-init byte-count proof
(`training/tests/test_sizecheck.py::test_packed_int4_bytes_match_formula_and_brotli`), and the fork's only
real quantizer is **int8 dynamic PTQ** (`pocket_tts/quantization.py`). So Gate 0 is blocked behind having
one trained width-256 pilot checkpoint, which is the planned es pilot anyway. Do not design around an int4
artifact that does not exist yet.

**Gate 1 — Muon-under-QAT sanity (hours, no full run)**
Take the synthetic flow pilot (`training/tinymodel.py`, runs on MPS in minutes) and add a fake-quant
wrapper matching the sizecheck format (symmetric per-row int4, fp16 scale) with an STE backward. Train
~200 steps with Muon and with AdamW, fp vs fake-quant, logging update-norm and momentum statistics.
Falsifier: if Muon+fake-quant update norms collapse or spike versus Muon-fp while AdamW+fake-quant is
well-behaved, Muon is the problem, independent of schedule — fix that first or run QAT arms under AdamW.
This isolates the one genuinely unstudied interaction before spending any real compute.

**Gate 2 — does from-scratch QAT stall, and is the stall the adaLN mechanism? (small, MPS-local)**
On the synthetic flow pilot at a reduced-but-real shape, run two arms at equal steps: (A) fp warmup for 20%
of steps then int4 fake-quant; (B) int4 fake-quant from step 0. Instrument per-layer activation RMS and the
adaLN `shift/scale/gate` magnitudes from step 0. Pre-registered reads:
- If B tracks A's loss curve within noise → from-scratch is fine on my model; C3 is answered "no penalty,"
  and I can skip the warmup machinery entirely (simplest path).
- If B stalls or diverges early *and* adaLN/flow-head activation RMS balloons → confirms the TerDiT
  mechanism in my model; the fix is an RMSNorm after `adaLN_modulation`, retest B before concluding
  anything about schedules. Do not read a stall caused by a known-fixable architectural quirk as evidence
  that from-scratch QAT is inferior.
- If B stalls *without* activation blowup → genuine optimization difficulty from early quantization; that is
  real evidence for warmup (C3 leans A) on my model.

**Gate 3 — the actual C3 comparison on the real width-256 model (only if Gates 0-2 justify it)**
Equal-total-step, equal-data arms on the width-256 es pilot, evaluated through ttseval on packed-int4
artifacts: A = 20% fp warmup → int4 QAT; B = int4 QAT from step 0; C = fp throughout → PTQ (the Gate 0
control, already needed). Pre-register the decision margin *before* running: e.g. "B is adopted if its
ttseval quality is within margin of A at equal steps, since it is simpler; A is adopted only if it beats B
by more than the run-to-run seed noise." Run ≥2 seeds for whichever arm wins the first pass, because the
Nielsen result's own caveat (small margins, unclear significance) applies doubly at my scale. Report both
quality-at-fixed-steps and steps-to-fixed-quality, because Fasoli showed from-scratch can win the first and
lose the second — and for a Mac-MPS-constrained project, steps-to-quality is the metric that costs me time.

**What would count as proof, honestly scoped.** I cannot prove a universal statement. What the above
establishes, if it runs, is a *local* answer: "on my 6M flow-matching model, with my int4 format and Muon,
from-scratch QAT is / is not worse than 20%-warmup QAT at equal compute, by more than seed noise." That is
the only claim I need to act on, and it is achievable on my venues. A general claim about from-scratch QAT
would need multiple model sizes and bit-widths and is not worth my compute.

## 4. Bottom line

- "Unproven" never meant "won't work," and the stronger original framing was wrong: from-scratch QAT is
  proven to work (C1) and to beat PTQ at low bits (C2). The only open question is whether it is the best
  use of a fixed step budget versus a short warmup (C3), and there the evidence is mixed, leaning warmup
  from one controlled 1B-LLM study and one speech study that shows from-scratch is quality-competitive but
  slower to a given quality.
- I have a named, checkable mechanism for how from-scratch could hurt *my* model specifically (unnormalized
  adaLN in the flow head, the TerDiT failure shape) — which turns the question from speculation into an
  instrumented experiment with a known cheap fix.
- Prove it locally in four gates: (0) confirm the int4 PTQ tax exists at all, else stop; (1) Muon-vs-AdamW
  fake-quant sanity on the synthetic pilot; (2) from-scratch vs warmup on the synthetic pilot with adaLN
  activation instrumentation to distinguish "architectural stall" from "real optimization difficulty";
  (3) the real equal-step three-arm comparison through ttseval with pre-registered margins and ≥2 seeds.
  Each gate is cheap and can independently end the inquiry.
