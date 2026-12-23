# Memory-efficient-training SoTA summary: verification + actionables

Research subsession output, 2026-12-23. Extends `2026-12-23-memory-efficient-training-playbook.md`
(which stays the operational reference); this doc verifies an external "Dec 2026 SoTA summary"
claim-by-claim against primary sources and extracts what, if anything, is new and applicable to
our 90M flow-matching pocket-tts fork (plain PyTorch, no HF transformers, no Triton; Muon; LSD
self-distillation; venues: 24GB M4 Air MPS + Kaggle T4).

Load-bearing claims were checked 2026-12-23 against arXiv papers, official docs
(docs.unsloth.ai, unsloth.ai, GitHub), and the MLX/mlx-lm ecosystem. Numbers I could not trace to
a primary source are flagged explicitly.

## 1. Verification table

| # | Claim in summary | Verdict | Primary-source evidence |
|---|------------------|---------|-------------------------|
| 1 | "ParaTTT (Parallel Test-Time Training, Dec 2026) exists" | CONFIRMED (exists) | [arXiv 2610.38255](https://arxiv.org/abs/2610.38255), Loo, Tumma, Rusch, Lechner (Liquid AI + collaborators), first version 2026-10-28. ParaTTT parallelizes **TTT memory layers** (nonlinear recurrent fast-weight memory) by making the exact token-by-token online-gradient-descent recurrence the fixed point of an iterated chunkwise-parallel computation. |
| 2 | "ParaTTT gives 7.3x faster full-model training with constant memory" | REFUTED (misstated) | The 7.3x figure is **training-speedup of TTT-layer models vs the TTT-MLP baseline** (which was several times slower than chunkwise-parallel linear recurrences), i.e. it closes a parallelism gap inside one layer family — it is not "full-model training" speedup vs transformers, and the Transformer baseline still won recall in the paper's own comparison (noted in third-party coverage of [arXiv 2610.38255](https://arxiv.org/html/2610.38255v2)). "Constant memory" refers to the recurrent **state staying fixed-size as the sequence grows** (an inference property), not constant training activation memory. ParaTTT is an architecture/kernel result for TTT layers, not a general training-memory trick. |
| 3 | "Unsloth is CUDA/ROCm-only; CPU/GGUF fallback on Mac" | REFUTED (outdated) as of Dec 2026 | [docs.unsloth.ai](https://docs.unsloth.ai/) and [unsloth.ai/docs/new/studio/install](https://unsloth.ai/docs/new/studio/install) (fetched 2026-12-23): "Unsloth Studio works on Mac devices for Chat and training and all features. You can run MLX models with Unsloth." Official macOS install via `brew install --cask unsloth`; community logs show "Hardware detected: MLX — Apple Silicon". Unsloth is now a Desktop app + Studio web UI + Core library; the Mac path is **MLX**, not "CPU/GGUF fallback". Caveat: the *classic* unsloth Python library with fused Triton kernels (QLoRA fast path) remains CUDA-only, and the Studio/MLX path targets supported HF/LLM architectures. |
| 4 | "Unsloth Studio" | CONFIRMED | [unsloth.ai/docs/new/studio](https://unsloth.ai/docs/new/studio) / GitHub [unslothai/unsloth](https://github.com/unslothai/unsloth): Studio is Unsloth's local no-code web UI for running and fine-tuning models (Desktop app and code-first Core are the other two modes). It is an LLM product (LoRA-style tuning, GGUF export, powered by llama.cpp + HF), not a general training framework. |
| 5 | "Unsloth QLoRA = 4-bit weights + fused backprop, manual autograd, fused RoPE/RMSNorm/CE kernels" | CONFIRMED (technique), CONFIRMED CUDA-only | Unsloth's own docs ([docs.unsloth.ai](https://docs.unsloth.ai/)) describe exactly this: 4-bit QLoRA fast path with hand-written Triton kernels and chunked/fused CE. All Triton/CUDA. Not portable to MPS, and its patcher assumes HF transformers model classes. |
| 6 | "mlx-lm QLoRA training is real and current" | CONFIRMED | Apple [mlx-examples](https://github.com/ml-explore/mlx-examples) `mlx_lm.lora --train`; LoRA and QLoRA (QLoRA is automatic when the base model is an MLX-quantized checkpoint) are documented, actively maintained, and current through 2026. This is the legitimate Mac-native fine-tuning path. Scope: supported HF-LLM architectures, not arbitrary PyTorch models. |
| 7 | "GaLore (8-bit/paged/low-rank optimizers)" | CONFIRMED (exists); applicability to us REFUTED | [arXiv 2403.03507](https://arxiv.org/abs/2403.03507) (Zhao et al., ICML 2024): up to 65.5% optimizer-state / 63.3% total-training-memory reduction vs BF16 AdamW baseline on LLM pretraining/fine-tuning. It replaces AdamW moments with a low-rank gradient projection. Our optimizer is already Muon (1 momentum buffer on 2D weights, Polar Express bf16) — the memory GaLore saves is memory we do not hold. At 90M params the whole optimizer state is ~0.3GB; activations dominate. |
| 8 | "adamw_8bit is the default for consumer" / bitsandbytes 8-bit optimizers | CONFIRMED on CUDA; REFUTED for our Mac venue | [bitsandbytes](https://github.com/bitsandbytes-foundation/bitsandbytes) officially supports CUDA (and partial ROCm/CPU). There is **no Metal/MPS backend**; Mac practitioners consistently report `AdamW8bit` unavailable (e.g. [lilting.ch failure log](https://lilting.ch/en/articles/mac-illustrious-lora-training-failure) 2026). On T4 it works, but at 90M with Muon it only touches the small aux-AdamW group (~0.2GB) — see playbook #10. |
| 9 | "QAT with FP8/fake-quant INT4/INT8, distilling directly into deployment precision (Liquid AI emphasis)" | QAT technique CONFIRMED; "Liquid AI emphasis" UNVERIFIABLE | Fake-quant QAT (straight-through estimator, quantize-dequantize in forward) is established: [torchao QAT](https://github.com/pytorch/ao), NVIDIA pytorch-quantization, and the QAT literature ([arXiv 1712.05877](https://arxiv.org/abs/1712.05877) LSQ; [arXiv 1906.04721](https://arxiv.org/abs/1906.04721) LEARNED STEP SIZE). Liquid AI does publish quantization work (e.g. their Nov 2026 int8 recurrent-LM result), but I found **no primary source** for the claim that Liquid AI emphasizes QAT-into-deployment-precision distillation. Treat that attribution as hype. The underlying idea (train against the quantized-forward model) is nonetheless sound and relevant to us — see actionables. |
| 10 | "Liquid AI hybrid short-conv/state-space layers replacing most attention" | CONFIRMED | Liquid's LFM2 architecture is a hybrid of short causal convolutions, gated delta-net linear attention, and a small fraction of full attention — their replacement for transformer attention. It is an **architecture choice**, not a drop-in memory optimization, and it is LLM-oriented. |
| 11 | "MeZO / zeroth-order as backprop-free fallback" | CONFIRMED (exists); poor fit for us — see actionables | [arXiv 2305.17333](https://arxiv.org/abs/2305.17333) (Malladi et al., NeurIPS 2023): fine-tunes with forward passes only, eliminating gradient/optimizer state. Follow-ups (SparseMeZO, [arXiv 2402.11592](https://arxiv.org/abs/2402.11592) benchmark) confirm it works but needs many more steps. |
| 12 | "Evolutionary merging" | CONFIRMED (exists); irrelevant here | [arXiv 2403.13187](https://arxiv.org/abs/2403.13187) (Akiba et al., "Evolutionary Optimization of Model Merging") and mergekit: merges already-trained model weights via evolutionary search. It is a post-training composition technique; it reduces no training memory and doesn't apply to a single-model fork. Included in the summary as filler. |
| 13 | "Sequence packing + tight context bounds" | CONFIRMED (standard practice) | Sequence packing is standard in LLM training (varlen/FA2 cu_seqlens, TRL `packing=True`). Our dataloader already does length bucketing: `num_bucket_batches` pools, sorts by row length, emits near-uniform batches ([fork dataloader/loader.py:349-382](ops/kaggle/pilot/out-v6/pocket-tts-fork/training/dataloader/loader.py)). True cross-window packing (concatenating independent audio windows into one row with block-diagonal attention) is the incremental step beyond bucketing — but our windows are ≤125 frames @12.5Hz, so padding waste after bucketing is small. |
| 14 | "Unsloth-style aggressive gradient checkpointing" | CONFIRMED | Standard `torch.utils.checkpoint`; already playbook #1. The summary adds nothing here. |

**Counts: 8 CONFIRMED, 3 REFUTED, 2 CONFIRMED-but-inapplicable-to-us (5, 13 technique-only), 1 UNVERIFIABLE attribution (the Liquid-AI-QAT emphasis).** The ParaTTT memory framing and the Unsloth-Mac claims are the two materially wrong/outdated items.

## 2. Actionables for tiny-tts, ranked by (quality-adjusted memory saving)/(implementation cost)

Ranking considers our real bottleneck: ~95% of the OOM is activations (frozen-Mimi decode path +
transformer intermediates over 125-frame windows), static state is only ~1.7GB. Techniques that
save optimizer/param bytes score low no matter how cheap.

### A1 (top). QAT into int4 — train the flow net against its own fake-quantized forward
- **Change**: add quantize-dequantize (QDQ) wrappers on the flow-LM Linear layers during training
  (straight-through estimator for gradients; weights dequantized to bf16/fp32 for the matmul, so no
  kernel work needed — pure PyTorch). Quantizer must match the deployment packing exactly (symmetric
  per-group int4, same group size as the 3MB packed target) so QAT precision == deployment precision.
  File-level: implement in our overlay near `training/pocket.py` (deviation list, like the dtype
  policy) wrapping `flow_lm` submodules after construction, not in the pinned fork; loss in
  `training/train.py` (flow-matching MSE) stays untouched. Optionally co-distill from the fp32 EMA
  teacher (already have EMA in `training/checkpointing.py`) to stabilize.
- **Memory effect**: small direct saving (weight storage could drop toward int8/int4 masters, but
  activations dominate anyway). The **real payoff is quality**, not memory: our deployment artifact
  is packed int4, so today every checkpoint pays a PTQ round-trip loss. QAT at the final stage
  eliminates that gap and directly optimizes the deployed metric. This is the one item in the
  summary that is strategically significant for us.
- **Quality risk**: moderate. QAT is well-established; risk is mostly hyperparameter (quantizer
  STE scaling, when to switch on — standard recipe: brief fp32 warmup, then QAT for the final
  fraction of training).
- **Venue**: both (pure PyTorch ops; runs identically on MPS and CUDA).
- **Cost**: medium (2-4 days incl. eval-through-ttseval of the packed artifact).

### A2. True sequence packing on top of existing bucketing (marginal)
- **Change**: concat 2-4 same-length audio windows per row with a block-diagonal causal mask, using
  per-window `attn_mask` in the existing `F.scaled_dot_product_attention` call
  ([pocket_tts/modules/attention.py:215]). On MPS, SDPA falls back to the math backend with an
  explicit mask anyway, so cost is roughly neutral; on T4 fp16 this raises effective batch without
  padding waste.
- **Memory effect**: modest (padding waste after bucketing is already small at ≤125 frames).
  Throughput gain on T4 is the more plausible benefit.
- **Quality risk**: none if the mask is correct; needs a unit test proving cross-window leakage is zero.
- **Venue**: both. Cost: low-medium (dataloader + mask plumbing + test).
- **Verdict**: do only if the T4 lane is throughput-starved; not a Mac lever.

### A3. Rejected with reasons (checked and declined)

- **MLX as an alternative training backend — REJECT (for now), revisit only if bf16 slowness is
  confirmed compute-bound.** mlx-lm QLoRA is real and current, and Unsloth's own Mac product runs
  on MLX, which confirms MLX training is a legitimate 2026 path. But: (a) it means porting the
  flow-matching transformer *and* the frozen Mimi codec to MLX — our overlay architecture
  (`training/pocket.py` sys.path overlay, dtypesel, pilot harness, dataloader) has no MLX
  equivalent; (b) Muon would need reimplementation on MLX arrays; (c) the payoff is speculative:
  our M4 bf16 "not faster per step" observation needs a compute-vs-memory-bound measurement first
  (`torch.mps.current_allocated_memory()` + per-op timing) — if steps are memory-bandwidth-bound
  on a fanless thermally-throttled Air, MLX's fused kernels help less than the summary implies.
  Honest cost: a multi-week rewrite of the training core for an unproven 2x-ish payoff, plus a
  second backend to maintain. First step if ever pursued: a 1-day MLX microbenchmark of one
  transformer block at our shapes vs MPS.
- **MeZO/zeroth-order for final-stage alignment — REJECT.** At 90M params it saves gradients +
  optimizer state (~0.7GB) while leaving the dominant activations untouched, and it needs ~2
  forward passes per step with many more steps to converge. It solves a problem (optimizer state
  at 7B+) we do not have.
- **GaLore — REJECT.** Replaces AdamW moments we do not hold (Muon is already 1-buffer); the paper's
  regime starts where AdamW state hurts (≥350M LLM training). Nothing to save at 0.3GB of optimizer state.
- **bitsandbytes 8-bit optimizer on Mac — REJECT (impossible) and low-ROI on T4.** No MPS backend
  exists (verified above); on T4 it saves ~0.2GB on the aux-AdamW group only — playbook #10 stands.
- **Unsloth (Core or Studio) — REJECT, structural.** Even with the new Mac/MLX support, it is an
  HF-transformers/llama.cpp product for supported LLM architectures; we have no transformers
  dependency and a custom conv+transformer audio stack. Nothing to reuse beyond inspiration.
- **ParaTTT / Liquid hybrid layers — REJECT.** These are architecture research for TTT-memory
  sequence models, not memory optimizations for an existing transformer. Swapping our attention
  for TTT/linear-attention layers is a different model, a different codec interface, and a full
  re-evaluation — outside "memory-efficient training" by any definition.
- **Evolutionary merging — REJECT.** Merges existing model checkpoints; single-model fork, nothing to merge.
- **FP8 training — REJECT.** No FP8 tensor cores on T4 or M4-class MPS; the hardware doesn't exist
  in our venues.

### A4. What the summary missed that matters for us (flow-matching-specific)
- **Fewer-step / trajectory-shortened distillation**: flow-matching training memory scales with the
  number of evaluated noise levels per batch; distilling toward fewer integration steps (consistency-
  style or step-distillation targets from the EMA teacher) reduces per-step activation work and
  inference cost together. Not a memory trick per se, but the summary is entirely LLM-text-framed
  and misses diffusion/flow-specific levers.
- **Checkpoint the Mimi decode path explicitly**: the frozen codec's decode over audio windows is a
  large fixed activation consumer; gradient checkpointing applied only to the flow transformer
  (playbook #1) leaves this on the table. This is the highest-value addition to playbook #1 and is
  purely an overlay change (wrap the mimi decode call in `torch.utils.checkpoint` inside the
  training step in `training/train.py`).
- **Teacher target caching** is already identified (playbook #3; `training/scripts/build_teacher_cache.py`
  exists) — the summary's "distillation memory" framing is LLM-KD-centric and misses that our
  teacher is a second full model on-device, which is a much bigger lever than any optimizer trick.

## 3. Verdict on the summary

**Not reliable enough to act on directly.** Roughly a third of its load-bearing claims are wrong,
outdated, or inflated:

- The **ParaTTT item is the most misleading**: it takes an architecture paper about parallelizing
  TTT memory layers and repackages it as "7.3x full-model training with constant memory". The paper
  itself shows transformers still beat the recurrent models on recall; the constant-memory claim is
  an inference-state property. It has zero applicability to our transformer.
- The **Unsloth-Mac claim is outdated** (Unsloth has shipped a Mac/MLX training path in Studio/Desktop
  during 2026) but its conclusion — that Unsloth is not our path — accidentally remains right, for
  structural reasons the summary didn't state (HF-transformers coupling).
- The **"adamw_8bit default for consumer"** line is CUDA-parochial; on our primary venue (MPS) it
  simply does not exist.
- The **Liquid AI QAT emphasis** could not be verified in any primary source — treat as confabulation
  or paraphrase drift.
- Filler items (evolutionary merging) and architecture items (GaLore) are dressed up as memory
  techniques for stacks whose bottleneck they don't address.

What survives verification and is actually new relative to our playbook: **mlx-lm QLoRA as the
legitimate Mac-native fine-tuning path** (context for future work, not a recommendation) and the
**general QAT-into-deployment-precision idea**, which — stripped of the Liquid AI attribution — is
genuinely strategic for us because our deployment format is quantized int4: training against the
fake-quantized forward eliminates the PTQ quality loss instead of merely reducing memory.

The summary's blind spot is architectural framing: everything is LLM-text-centric. For a
flow-matching audio model, the dominant memory terms (activation graph over the codec decode path,
second on-device teacher model, noise-level evaluations) are exactly the ones it never mentions.
Our playbook remains the operative document; this doc adds A1 (QAT) and the Mimi-decode
checkpointing note as its only material extensions.
