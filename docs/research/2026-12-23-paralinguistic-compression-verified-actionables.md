# Para-linguistic compression claims: verification + actionables for tiny-tts

Research subsession output, 2026-12-23. Stacks on
`2026-12-23-memory-sota-verified-actionables.md` and the operational baseline
`2026-12-23-memory-efficient-training-playbook.md` (+ `2026-12-23-mps-training-measurements.md`);
does not duplicate them. Claims verified 2026-12-23 against arXiv papers, official repos, and the
Moshi/Mimi primary sources. Numbers not traceable to a primary source are flagged.

**Framing note (read first):** the input text assumes a *single-language para-linguistic*
product. tiny-tts is **multilingual by design** (es/fr/de/ko per-language shards → hard-routed MoE
composition, `2026-12-22-moe-composition-design.md`, iteration plan M5) with a ~3MB packed-int4
WASM target and mimi 12.5Hz latents as committed infrastructure. Per AGENTS.md the companion docs
in ~/Documents are ground truth; this doc records evidence and applicability, it does not re-decide.

## 1. Verification table

| # | Claim | Verdict | Primary-source evidence |
|---|-------|---------|-------------------------|
| 1 | "DPHuBERT-style joint structured pruning + distillation exists" | CONFIRMED | [DPHuBERT, arXiv 2305.17651](https://arxiv.org/abs/2305.17651), Peng, Sudo, Muhammad, Watanabe, INTERSPEECH 2023; [code](https://github.com/pyf98/DPHuBERT). Task-agnostic compression of HuBERT-Base by **joint** structured pruning (CNN channels, attention heads, FFN) + knowledge distillation, letting the architecture be searched rather than pre-specified. Outperforms pure distillation (DistilHuBERT) on most SUPERB tasks. The summary describes the method accurately. |
| 2 | "40-70% of capacity removable from multilingual speech encoders before quality degrades" | PARTIALLY CONFIRMED (range traceable, "before degrades" is load-bearing and task-dependent) | DPHuBERT's main table compresses HuBERT-Base (~95M) to ~30M params (~70% removal) with retained SUPERB scores **because joint distillation recovers pruning damage**; their ablation (Table 2) goes to 98% sparsity where accuracy collapses. So "40-70% with joint distillation" is a fair reading of DPHuBERT; without the distillation half of the recipe the range shrinks sharply. The summary's flat phrasing omits the necessary condition. |
| 3 | "Taylor importance I=(∂L/∂w · w)² is first-order Taylor scoring" | CONFIRMED (with a nuance) | First-order Taylor importance comes from [Molchanov et al., ICLR 2017, arXiv 1611.06440](https://arxiv.org/abs/1611.06440): I = |ΔL| ≈ |g·w| from a first-order Taylor expansion. The **squared** form (g·w)² is a magnitude-weighted variant used in later structured-pruning works (e.g. LLM-Pruner family). Squaring does not make it second-order — true second-order criteria use the Hessian/OBD (LeCun et al. 1990). The summary's formula and "first-order" label are both correct. |
| 4 | "Protect early/middle layers: pitch/timbre/rhythm live there, deep layers carry semantics" | CONFIRMED in direction, overstated in strength | Consistent with layer-probing literature: wav2vec2/HuBERT probing shows paralinguistic/acoustic information peaks in **middle** layers while content/semantic information grows toward the top (the SER-finetuning literature, e.g. wav2vec2-emotion line of work, and [arXiv 2611.02602](https://arxiv.org/html/2611.02602v1) "How Much Prosody Does Your ASR Encoder Already Know", 2026, which documents how prosody is represented and where it collapses in ASR encoders). The sharp "protect early/middle" rule is a heuristic abstraction — the papers show graded, task-dependent distributions, not a clean cut. |
| 5 | "Falcon3-Audio ablation: keep audio-text connectors as simple 2-layer MLPs" | PARTIALLY CONFIRMED (ablation exists; the exact '2-layer MLP' detail unverified) | [Falcon3-Audio, arXiv 2509.07526](https://arxiv.org/abs/2509.07526) (TII, ASRU 2025): built on a Whisper encoder + Falcon3 LLM; the abstract states their ablations found "intricate cross-attention connectors are not required for strong performance". That supports "simple connector suffices" as a direction. From the abstract I could not verify the specific claim that the ablation compared *2-layer MLP* against alternatives, nor that a 2-layer MLP won. Treat the specific number as UNVERIFIED. Also note: this is an audio-LLM (encoder → LLM) finding, not TTS evidence. |
| 6 | "Conformer/hybrid short-conv blocks because para-linguistic cues are local in time" | PLAUSIBLE / UNVERIFIABLE as stated | Conformers ([Gulati et al. 2020, arXiv 2005.08100](https://arxiv.org/abs/2005.08100)) pair local convolutions with attention and are the default in ASR/TTS for good reasons. But I found no primary source establishing "para-linguistic cues are local in time, therefore replace attention" as a *finding* — long-range prosody (sentence-level intonation, declination, discourse pauses) is precisely not local. This is a design opinion dressed as a result. |
| 7 | "DoRA is real (arXiv 2402.09353) and mlx-lm supports it" | CONFIRMED (with version caveat on mlx) | DoRA: [arXiv 2402.09353](https://arxiv.org/abs/2402.09353) (Liu et al., ICML 2024), weight-decomposed LoRA (magnitude + direction). MLX: mlx-lm historically ships a DoRA tuner (`--fine-tune-type dora`, `tuner/dora.py`); however one third-party changelog ([mlx-optiq](https://mlx-optiq.com/changelog/archive)) reports mlx-lm 0.31.x shipping only `LoRALinear`. Verify the installed mlx-lm version's `tuner/` before relying on DoRA there. Irrelevant to our training path anyway (we do not use HF/PEFT). |
| 8 | "Offline layer-to-layer distillation with disk-cached teacher features" | CONFIRMED (standard, and already ours) | Layer-to-layer (hint-based) distillation is FitNets ([arXiv 1412.6550](https://arxiv.org/abs/1412.6550)) and standard practice. Our fork already has the infrastructure: `training/scripts/build_teacher_cache.py`, `training/dataloader/teacher_cache.py` (pinned fork at `ops/kaggle/pilot/out-v6/pocket-tts-fork/`). Playbook item 3 already recommends using it. |
| 9 | "Do NOT over-downsample: 12.5-25 tokens/sec blurs micro-pauses/jitter/laughs; keep ~50Hz" | NOT SUPPORTED by the evidence I found; the direct evidence is thin on both sides | Counter-evidence found: [U-Codec, arXiv 2510.16718](https://arxiv.org/abs/2510.16718) "Ultra Low Frame-rate Neural Speech Codec" reports the **12.5Hz configuration yields the highest objective naturalness in their study** and WER holds even at 5Hz. Mimi itself runs 12.5Hz × 8 RVQ codebooks (semantic + acoustic split) at ~1.1kbps and was designed for expressive full-duplex speech ([Moshi release, Kyutai 2024](https://kyutai.org/2024/09/18/moshi-release.html), [Moshi paper arXiv 2410.00037](https://arxiv.org/abs/2410.00037)). What I could **not** find: any primary study isolating micro-pause timing, pitch jitter, or laughter burst fidelity at 12.5Hz vs 50Hz. The warning is a plausible hypothesis, not an established result. See §2. |
| 10 | "Never aggressively quantize acoustic front-ends (mel projections, conv stems, duration/pitch predictors); 4-bit QAT safe for transformer body" | CONFIRMED (as standard QAT guidance) | Matches the QAT sensitivity literature and practice ([LSQ, arXiv 1712.05877](https://arxiv.org/abs/1712.05877); torchao QAT docs): first/stem layers and quantizer-sensitive small modules are where PTQ/QAT damage concentrates; deep transformer bodies tolerate 4-bit QAT well. Consistent with, and complementary to, the QAT-into-int4 actionable in `2026-12-23-memory-sota-verified-actionables.md` (A1). |
| 11 | "Aggressively shrink vocabulary/embedding tables for single-language coverage" | CONFIRMED as arithmetic, CONFLICTING for our multilingual design (partially) | At width-256 the 4000-bin text embedding is 1.0M of ~6M params (width-reduction doc §1) — the table is the single largest non-backbone block, so shrinking it is real savings **per shard**. But our tokenizer analysis shows the binding constraint is coverage, not bloat: ko fertility 3.34 pieces/word with 28.6% byte-fallback on digits (`2026-12-22-width-reduction-tokenizer-design.md`, `2026-12-22-qwen3-tts-tokenizer-recon.md`) — ko needs *more* bins/verbalizer coverage, not fewer. Language-specific right-sizing (not blanket shrinking) is the reconciled position; the unified tokenizer work already plans for it. |
| 12 | "Higher-rank LoRA/DoRA on K/V projections with 4-bit frozen QLoRA base on MLX" | CONFIRMED as available technique; NOT APPLICABLE to our training recipe | mlx-lm QLoRA + `--fine-tune-type dora` exist (§7). But we train full-parameter (width-reduced students distilled from an 80M teacher — per-language capacity wins at 4MB, MoE doc §0), not adapters on a frozen base. LoRA/DoRA on K/V is an LLM-fine-tuning recipe; nothing in our stack consumes it. If we ever adapter-tune an MLX-hosted LLM (e.g. verbalizer components), the recipe transfers verbatim. |
| 13 | "Structured task/language-specific pruning" | CONFIRMED as established method | DPHuBERT (§1) plus the wider structured-pruning literature. "Language-specific" pruning of a multilingual encoder is a real niche (per-language subnetworks of XLSR-style models); for us it maps onto per-language shards rather than pruning a shared multilingual model. |
| 14 | "Cap chunks to 3-10s instead of raising frame rate" | CONFIRMED as practical trade-off (our context is 10s @12.5Hz already) | Keeping short bounded windows with low frame rate is exactly the pocket-tts design (windows up to 10s, ~125 frames). No new information. |

**Counts: 8 CONFIRMED, 4 PARTIALLY CONFIRMED / direction-only (2, 5, 6, 13-adjacent wording in 11), 1 UNVERIFIABLE-in-both-directions (the 12.5Hz micro-prosody harm claim, #9), 1 CONFIRMED-but-inapplicable (12).** No outright fabricated citations this time (unlike the previous summary's "Liquid AI QAT emphasis"); the problems here are LLM-centric framing and one unsupported warning (#9) that happens to attack our codec.

## 2. The codec tension: can mimi 12.5Hz carry para-linguistic detail?

This is the highest-stakes question in the text for us because mimi at 12.5Hz is committed
infrastructure and the text's warning, if true, implies an architecture change.

**What the evidence actually says:**

- Mimi's design is explicitly semantic + acoustic at 12.5Hz × 8 codebooks ([Moshi paper](https://arxiv.org/abs/2410.00037)); its training objective and the Moshi demos target natural, expressive
  conversational speech — prosody-rich by intent, though Kyutai report no controlled micro-prosody
  fidelity measurements.
- The strongest direct counterevidence to the warning is [U-Codec (arXiv 2510.16718)](https://arxiv.org/abs/2510.16718): across their frame-rate sweep, 12.5Hz gave the *highest* objective
  naturalness, and recognition content survived even 5Hz. Low frame rate is not, by itself, a
  prosody death sentence — acoustic codebook depth matters more than frame rate for spectral detail.
- The warning's mechanism (an 80ms frame cannot represent sub-80ms pause boundaries or pitch jitter)
  is physically reasonable: mimi's temporal receptive field smooths within-frame timing. Whether
  *perceptually relevant* pause/jitter detail is lost is exactly what nobody has measured directly,
  as far as I could verify in this session.
- Adjacent evidence: disentangled codec work (FreeCodec [arXiv 2412.01053](https://arxiv.org/abs/2412.01053), AugCodec [arXiv 2606.21893](https://arxiv.org/abs/2606.21893), TQCodec) puts prosody on
  dedicated token streams *at low total rate*, suggesting the field's answer to "where does prosody
  live at low bitrates" is disentanglement, not higher frame rate.

**Honest assessment:** the evidence is *thin on both sides*. 12.5Hz latents demonstrably carry
expressive speech (Moshi), and there is no study establishing micro-prosody loss at 12.5Hz vs 50Hz.
The text's warning is a hypothesis, not a result — but it is a *testable* hypothesis and our repo
already owns the instruments.

**Cheapest decisive measurement for our exact setup (proposal, not a decision):** reuse the
decoder-probe kernel infrastructure (`2026-12-22-decoder-probe-design.md` /
`2026-12-22-decoder-probe-verification.md`) in a new mode:

1. Take an emotional/spontaneous speech eval set (laughter, breaths, hesitations, varied pauses;
   IEMOCAP-style + our own hardtext renderings).
2. Encode→decode through the frozen mimi at 12.5Hz; compute (a) F0-contour correlation/RMSE vs
   original, (b) pause-boundary timing error (VAD-boundary F1 at ±50ms/±100ms tolerance), (c)
   spectral detail proxies (band-energy ratios in laughter/breath regions), (d) small listening test
   or a proxy MOS estimator.
3. Compare against a resynthesis control (vocoder from ground-truth mel/features) to separate
   codec loss from analysis loss.

Cost: ~1-2 days, all on-device, no training. Interpretation contract agreed in advance: if pause
timing error at ±100ms tolerance is small and F0 correlation is high, the warning is refuted *for
us* and the codec question closes; if pause boundaries systematically smear, that is evidence for
`docs/decisions.md` against the committed codec — but even then the fix to evaluate first is
acoustic-codebook depth / a disentangled prosody side-channel, not necessarily 50Hz frames
(sequence length at 50Hz × 10s = 500 frames also collides with our memory playbook's activation
budget on 24GB).

## 3. Actionables, ranked, with architecture tags

Tags: **[shards]** per-language shard work · **[MoE]** MoE composition · **[both]** · **[conflict]** conflicts with committed architecture.

### P1. Offline teacher-feature caching for the LSD teacher — promote from "possible" to default for shard training
- **What**: run `training/scripts/build_teacher_cache.py` once per shard; train students against
  disk-cached teacher targets (`training/dataloader/teacher_cache.py` already in the pinned fork).
  This is the text's "offline layer-to-layer distillation with disk-cached features", already
  playbook item 3 — the new evidence adds nothing technically, but the para-linguistic framing
  strengthens the *why*: for prosody-rich targets, teacher features carry the para-linguistic
  detail the 6M student cannot learn from text alone.
- **Effect**: removes the second full model from training memory (playbook: ~0.3GB params + all
  teacher activations), and removes teacher forward from the step (MPS step time win).
- **Risk**: low; targets get slightly noisier — verify eval metric (playbook audit).
- **Tag: [shards]**, harmless to MoE (experts inherit distilled students either way).

### P2. Run the mimi micro-prosody fidelity probe (§2) before any frame-rate or codec debate
- **What**: the measurement in §2. This is the only honest way to engage the text's central attack
  on our codec. Until it runs, the "12.5Hz blurs micro-prosody" claim and its opposite both rest on
  anecdotes.
- **Cost**: 1-2 days, zero training. **Tag: [both]** — the codec decision binds shards and MoE equally.

### P3. Language-right-sized text vocabularies per shard (NOT blanket shrinking)
- **What**: size each language's text embedding to that language's measured fertility/coverage
  (es/fr/de likely smaller; ko needs its coverage *fixed* first — 28.6% digit byte-fallback is the
  real problem, addressed by the verbalizer frontend already designed). At width-256 the table is
  1.0M/6M params; right-sizing + the unified tokenizer plan can reclaim a few hundred KB of the 3MB
  budget per shard.
- **Risk**: low if coverage metrics gate the size (per-language piece-coverage ≥ target on held-out
  text). **Tag: [shards]**; for **[MoE]** the composition design already assumes per-shard tables
  with a shared runtime tokenizer — keep table size per language in the MoE byte budget sheet.

### P4. QAT layer-sensitivity map before 4-bit QAT (connects to previous doc A1)
- **What**: the text's "don't quantize acoustic front-ends" is the one quantification claim that
  survives verification and it refines our QAT-into-int4 actionable: run a sensitivity pass
  (per-module PTQ-at-4bit loss delta on a held-out batch) to build the keep-bf16 list (conv stem,
  mel/input projections, flow head interface) before enabling QAT on the transformer body.
- **Cost**: ~half a day on top of A1. **Tag: [both]**.

### Rejected / parked with reasons

- **Conformer or short-conv replacement of attention — REJECT [conflict if taken literally].** Our
  model is a flow-matching transformer over mimi latents; the "prosody is local" motivation (#6) is
  an opinion, and long-range intonation/pause structure is not local. This would be a new
  architecture, a full re-evaluation, and a breach of the committed stack. Evidence that would
  reopen it: P2 showing mimi latents are fine *and* attention ablation showing our 6-layer
  width-256 student is attention-starved.
- **Structured pruning of the flow LM (DPHuBERT-style) as the shrink path — REJECT in favor of the
  committed width reduction [conflict if substituted, complementary in one narrow way].** We already
  chose width reduction (6-layer d256, ~6M params) with large-teacher distillation; the adversarial
  report's "warm-started structured reduction beats searched or cold-started small architectures"
  covers this ground. Where DPHuBERT genuinely adds something: **at scale-up time**, if the es/fr
  scale-up shards over-train relative to the 3MB budget, DPHuBERT-style *joint* pruning+distillation
  from the trained 80M shard model is a stronger shrink than pure structured truncation — file as a
  scale-up fallback, not a plan change. Tag: [shards], parked.
- **Taylor-importance scoring for layer/head pruning — PARK.** The formula is verified-correct (#3),
  and it is the right tool *if* we ever prune (the DPHuBERT fallback above). At the width-reduced
  target there are no layers left to prune (6 layers, all load-bearing per the width doc's budget
  arithmetic). Implement it only inside the DPHuBERT fallback evaluation.
- **Layer-protection rules ("protect early/middle") — PARK as a heuristic.** Direction confirmed
  (#4), but with a 6-layer student the rule has almost no degrees of freedom; if the DPHuBERT
  fallback runs, protect only the first conv/embedding-adjacent block per #10's sensitivity list
  and let the scorer decide the rest empirically.
- **2-layer MLP connector / Falcon3-Audio transfer — NOT APPLICABLE.** We are not an audio-LLM; we
  have no audio-encoder→LLM connector to simplify. The finding does not transfer to a TTS flow
  model. If a future MoE routing/gating network is designed, "simple beats intricate" is a
  reasonable prior — that is the entire transferable content.
- **LoRA/DoRA on K/V with QLoRA base on MLX — NOT APPLICABLE [conflict with full-parameter recipe].**
  Our training is full-parameter distillation, not adapter tuning (§12). Park until/unless an
  MLX-hosted LLM component (verbalizer) needs adapter tuning — then `--fine-tune-type dora` is the
  starting point, after checking the installed mlx-lm version actually ships the DoRA tuner.
- **50Hz frame rate / longer chunks — REJECT [conflict + unsupported].** The warning behind it is
  unverified (#9), 50Hz would triple sequence length against our measured activation budget
  (mps-measurements doc: activations dominate; bf16 batch-4 fits at ~2.2 rows/s at 125 frames), and
  the codec is committed. P2 is the only sanctioned path to revisit this.

## 4. Verdict on the text

**Reliability: medium — higher than the previous summary, but framed for a different product.**

Right: DPHuBERT is real and accurately described; the Taylor formula is correctly cited; the
quantization sensitivity guidance (#10) is standard-correct and usefully refines our QAT plan; the
"simple connector suffices" direction has a real (if imprecisely cited) ablation behind it; and the
teacher-caching advice endorses infrastructure we already own.

LLM-centric noise: the LoRA/DoRA-QLoRA recipe, the connector ablation, and most of the pruning
section assume an audio-LLM fine-tuning context. For a 90M flow-matching TTS student trained
full-parameter with Muon and LSD, they describe tools we would not pick up. The Conformer
prescription is a design opinion without the cited evidential basis.

Missed, from our perspective: (a) it never asks whether *codec* frame rate or *codec* acoustic
depth carries prosody — the field's actual 2024-2026 answer trend is disentangled prosody tokens
(FreeCodec/AugCodec), which is a more plausible upgrade path for us than 50Hz frames; (b) it says
nothing about teacher-memory interaction with prosody fidelity (cached features change what the
student can learn — P1's real risk); (c) it treats vocabulary shrinking as free, where our measured
ko coverage data shows vocabulary *under*-coverage is our binding constraint.

Net: two actionables survive (P1 teacher-cache promotion, P3 language-right-sized vocab), one
measurement is mandatory before the codec question can even be discussed (P2), one refinement to
existing QAT work (P4), and one parked fallback for scale-up (DPHuBERT-style joint pruning if the
shards over-train). Everything else is either inapplicable to a non-LLM flow-TTS stack or in
conflict with the committed multilingual MoE architecture.
