# QAT-first training for tiny-tts: can we benefit, and how would we know

Research subsession output, 2026-12-23. Follow-up to `2026-12-23-memory-sota-verified-actionables.md`
(A1: QAT-into-int4) and `2026-12-23-paralinguistic-compression-verified-actionables.md` (P4: QAT
layer-sensitivity map). Question: should we train the width-reduced ~6M students **quantization-aware
from the start** (or from early in training), instead of training fp and converting with PTQ at the
end? Verdict up front: **yes, conditionally — but the evidence mandates a PTQ-baseline gate first
and a warmup-before-QAT schedule, and the "from step 0" variant is unproven even in the literature.**

## 1. What the primary sources establish

**QAT is now standard practice at the exact product class we target.**

- **KittenTTS** (KittenML; our market calibration point, Kitten Pico 3.97MB int4) ships both its
  transformer encoder and its neural vocoder trained with QAT — "quantization error is introduced
  during the training process itself, rather than applied afterward" ([NYU product page](http://rits.shanghai.nyu.edu/ai/kittentts-state-of-the-art-voice-synthesis-in-under-25-mb/),
  2026; [KittenML/KittenTTS](https://github.com/KittenML/KittenTTS)). This is the strongest
  existence proof that QAT-trained tiny TTS ships at consumer quality. Caveat: product materials,
  not a peer-reviewed ablation; treat the "QAT was necessary" direction as likely but unquantified.
- **BitTTS** ([arXiv 2506.03515](https://arxiv.org/abs/2506.03515), 2025) is the only primary study
  I found of QAT *in TTS specifically*: 1.58-bit (ternary) QAT + weight indexing on a JETS-like
  conv acoustic model + HiFi-GAN, ">80% size reduction with comparable or higher naturalness MOS".
  Two transferable findings: (a) QAT at extreme bit-widths works for speech generation, not just
  classification; (b) they applied QAT **to the vocoder too** (with the final output conv kept
  higher precision — consistent with our "protect front-ends" guidance). Their claim that "QAT has
  not been explored in the TTS field" was accurate in 2025 and still nearly is in 2026.

**For generative/diffusion-family models, PTQ degrades and QAT recovers, but QAT-from-scratch is
cited as expensive.**

- [Q-DM, arXiv 2306.00978](https://arxiv.org/abs/2306.00978): "QAT is not efficient due to the high
  training cost, while PTQ suffers from large accuracy degradation" — the standing trade-off; their
  answer is a PTQ method, not QAT.
- [Q-Diffusion, arXiv 2302.04304](https://arxiv.org/abs/2302.04304): QAT fine-tuning of diffusion
  models at 4-bit W8A8 recovers PTQ loss, with **short fine-tuning**, not from-scratch training.
- ECCV 2024 diffusion-PTQ work notes quantization error accumulates across denoise steps — the
  flow/iterative setting is where PTQ hurts most, which is exactly our regime (flow matching).

**Tooling: torchao QAT is mature enough that we don't need to write fake-quant ourselves.**

- Stable API: `quantize_(model, QATConfig(base_config=Int4WeightOnlyConfig(group_size=G)))`
  inserts fake-quant; `Int4WeightOnlyConfig` as base is the stable path (per-lobehub skill mirror of
  torchao docs; `Int8DynamicActivationInt4WeightConfig` moved to prototype in v0.16.0). Weight-only
  int4, group size configurable — matches our packed-int4 deployment shape
  ([torchao QAT README](https://github.com/pytorch/ao/blob/main/torchao/quantization/qat/README.md)).
- torchtune's QAT recipe (Llama3, int4) recovers **96% of hellaswag / 68% of wikitext-PPL PTQ
  degradation** with a QAT *fine-tune phase*, i.e. the established recipe is fp-train → short QAT
  fine-tune, not QAT from step 0 ([torchao PyPI notes](https://pypi.org/project/torchao/0.11.0/)).
- LSQ/LSQ+ ([arXiv 1712.05877](https://arxiv.org/abs/1712.05877), [arXiv 1906.04721](https://arxiv.org/abs/1906.04721)):
  learned step sizes make low-bit QAT train stably; relevant if our own fake-quant needs tuning.

**What the literature does NOT contain (flagged):** any controlled comparison of *from-scratch QAT*
vs *fp-train → PTQ* at tiny scale (≤10M params) for generative audio. BitTTS does QAT (from scratch,
but no fp-control arm quoted in the abstract page I verified); torchtune/torchao QAT is always a
fine-tune phase. So "QAT-first from step 0" is a bet, "QAT after warmup" is the supported recipe.

## 2. What QAT-first would and would not buy us

**Buys:**

1. **Elimination of the PTQ quality tax on the deployed artifact.** Our shipping format is packed
   int4 (~3MB); today every checkpoint pays a post-hoc quantization whose loss we measure only at
   eval time. QAT makes training loss == deployment-loss; the eval number we optimize is the number
   users get. At 4-bit this is where PTQ genuinely degrades (the PTQ-vs-QAT literature above; at 8-bit
   PTQ we'd not bother).
2. **Capacity allocation under quantization noise.** A 6M student has almost no redundancy to
   absorb quantization error. Training through fake-quant lets gradient descent spend the 6M params
   knowing the precision floor — plausibly worth more at 6M than at 7B, not less (the LLM QAT
   results are the only large-N evidence; direction should transfer, magnitude unknown).
3. **Compatibility with LSD distillation.** The teacher cache path (playbook #3 / paralinguistic
   doc P1) already separates teacher from student; QAT touches only the student forward, so it
   composes cleanly. Co-distilling from the fp32 EMA teacher while the student trains fake-quant
   is the standard QAT+KD pattern and stabilizes low-bit training.
4. **No new dependencies.** torchao QAT is native PyTorch (works on MPS/CUDA identically); no
   Triton, no HF. Fits our overlay architecture (wrap `flow_lm` Linears in our overlay, fork untouched).

**Does not buy (honest):**

1. **No training memory or speed saving with weight-only fake-quant.** Masters stay fp32/bf16
   (Muon needs real-valued weights for orthogonalization; STE gradients flow through the
   quantize-dequantize). Training memory is unchanged; no MPS step-time win. (int4 *masters* +
   Muon is an open research question, not a plan.)
2. **Not free of risk.** From-scratch QAT can destabilize early training (quantization noise ≫
   gradient signal in the first steps; this is why every established recipe warms up in fp first).
   Muon-on-STE-gradients is unstudied territory: orthogonalizing a straight-through gradient of a
   piecewise-constant forward is exactly the kind of interaction that can silently misbehave
   (e.g., momentum dominated by quantizer-boundary noise). Cheap to test, must be tested.

## 3. Correctness-critical requirement: fake-quant must equal the packer

QAT learns the noise of *its* quantizer. If our WASM packing (runtime/ int4 pack path) differs in
symmetry, group size, zero-point handling, or scale dtype from the fake-quant used in training,
QAT optimizes the wrong noise and we pay both the QAT tax and the PTQ loss. Actionable before any
training: extract the packing kernel's exact quantizer (group size G, symmetric/asymmetric,
zero-point domain) and instantiate the torchao fake-quant config from those parameters — or write a
~30-line `FakeQuantLinear` matching it byte-for-byte and verify round-trip parity (pack(fake_quant(w))
== pack(w) for all quantized tensors) as a unit test. This is the previous doc's P4, hardened from
"nice to have" to **blocking**.

## 4. Recommended sequence (evidence-ordered, cheapest information first)

1. **PTQ baseline gate (do this week).** Train the es width-reduced pilot fp/bf16 (as already
   planned), then pack int4 and measure the WER/MOS-proxy delta through ttseval. Pre-register the
   decision threshold: if PTQ loss ≤ small margin, QAT is not worth its complexity — stop.
   Rationale: at 6M params, int4-groupwise PTQ may already be near-lossless; the entire QAT case
   rests on this number being big.
2. **Sensitivity map (P4).** Per-module PTQ-at-4bit loss deltas → keep-list (conv stem, input/speaker
   projections, flow head interface, per BitTTS's protected final convs) quantized at bf16/int8.
3. **Two-arm proof if the gate fails** (~2 local MPS pilot runs, ~1.6h each per
   `2026-12-23-mps-training-measurements.md`, both venues identical code):
   - **Arm A (supported recipe):** fp/bf16 train → switch to deployment-matched weight-only fake-quant
     at ~20% of training (post-warmup, torchao `QATConfig(Int4WeightOnlyConfig(G))`, keep-list excluded)
     → finish training → pack → eval.
   - **Arm B (the bet):** same but QAT from step 0. Only worth running if Arm A shows QAT helps but
     the switch-point hurts; otherwise skip.
   Both evaluated through the harness only (AGENTS.md rule 1), dual-ASR WER + fixed prose set +
   MOS-proxy; pre-registered margin for "QAT version is not worse".
4. **Muon sanity under QAT:** before either arm, run the 10-step pilot with fake-quant on, log
   Muon update norms and momentum-buffer statistics vs fp — flag if update norm distribution
   collapses or spikes at quantizer boundaries. 30 minutes, kills the biggest unknown early.

## 5. Verdict

**We can benefit, and the case is stronger for us than for typical LLM pipelines**: our artifact
is quantized by design, our model is at the size where PTQ has least redundancy to hide behind, our
market reference (Kitten) ships QAT-trained, and BitTTS proves QAT works for speech generation at
far more extreme bit-widths than int4. But the evidence supports **"PTQ gate, then QAT-after-warmup
fine-tune"** — the from-scratch-QAT variant is unproven even in the literature and should only be
tested a second arm after the supported recipe demonstrates value. The single blocking
precondition is fake-quant/packer parity (§3); the single biggest unknown is Muon-under-QAT (§4.4),
both cheap to settle before committing GPU time.

## 6. SUPERSEDED 2026-12-24 — read this before acting on §4 or §5

The claim that from-scratch QAT is unproven, and the resulting recommendation that it be tested only
as a second arm after the warmup recipe, are **withdrawn by measurement**. See
`2026-12-24-qat-from-scratch-spike-results.md` and `2026-12-23-qat-from-scratch-proof.md`.

What the spike changed:

- **From-scratch QAT is proven to work**, not a bet. The original wording collapsed three distinct
  claims; only the narrow one (from-scratch vs warm-start at equal compute) was open, and it is now
  measured.
- **No warmup phase is needed for us.** From-scratch fake-quant matches a 20% fp warmup within seed
  noise on the real flow head (held-out 0.1369 +/- 0.0045 vs 0.1494 +/- 0.0041, 3 seeds). Arm A and
  Arm B in §4.3 are therefore not worth running as separate training runs; quantize from step 0.
- **The keep-list replaced the schedule as the load-bearing decision.** Protecting the input
  projection, final output head, and adaLN modulation path is what matters; quantizing the modulation
  path too costs ~58% more held-out loss. The §4.2 sensitivity map is still needed, but its output
  should be a keep-list, not a switch point.
- **Muon-under-QAT is settled and favourable.** Update norms are stable under fake-quant, and Muon
  beats AdamW under int4 (held-out 0.141 vs 0.232). §4.4's open question is closed; keep Muon.
- **The §4.1 PTQ gate is still open and still first.** No trained int4 checkpoint exists yet, so the
  PTQ tax is unmeasured. If it is near-lossless, the QAT question closes and none of the above
  matters.

The earlier literature reading was directionally right about one thing only: the PTQ gate comes first.
