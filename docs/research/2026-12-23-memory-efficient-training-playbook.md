# Memory-efficient training playbook: pocket-tts flow LM on 24GB Mac / Kaggle T4-L4

Research subsession output, 2026-12-23. Items marked unverified were not web-checked; spot-check before treating as ground truth: Unsloth MPS support, torch 2.9 MPS SDPA backends, bitsandbytes MPS, current MPS allocator-leak status.

Verified codebase facts (this fork):
- `training/train.py:221-222, 433-434`: `torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda")` — MPS trains in pure fp32 today (NB: our overlay pocket.py now gates on dtype policy instead, same effect for the fp32 default).
- `training/modules/muon.py`: `MuonWithAuxAdam` — Muon momentum buffer = 1x params (fp32) on 2D weights only (line 142-146); aux AdamW = 2x on embeddings/head/1D params. Polar Express already computes in bf16 (line 50-61).
- `training/checkpointing.py:24,52`: `EMA.shadow` is a full fp32 copy of tracked weights kept on the model's device.
- `training/modules/builders.py:108`: distillation teacher is `copy.deepcopy(flow_lm)` — full second model in memory; frozen, `eval()`.
- `pocket_tts/modules/attention.py:215`: `F.scaled_dot_product_attention` with `is_causal=True` path; on MPS this dispatches to the math backend.
- Frozen Mimi encoder already runs under `no_grad` (`training/train_utils.py:99`).
- A teacher-cache path exists: `training/scripts/build_teacher_cache.py`, `training/dataloader/teacher_cache.py`.

Memory budget sanity check (90M params, fp32): params ~0.36GB, grads ~0.36GB, Muon momentum ~0.3GB, aux AdamW small, EMA ~0.36GB, frozen teacher ~0.3GB → ~1.7GB static. The batch-2 >30GB OOM is ~95% activations (transformer intermediates + Mimi decode path over ~125-frame windows) plus allocator fragmentation. Activation memory is the target.

## (a) Ranked technique table

| # | Technique | Est. saving | Quality risk | Cost | Applicability |
|---|-----------|-------------|--------------|------|----------------|
| 1 | Activation/gradient checkpointing (`torch.utils.checkpoint`) on every transformer block; selective on conv/MLP blocks | 60-85% of activations | None (exact recompute; ~25-35% step slowdown) | Low | Generic PyTorch |
| 2 | bf16 autocast on MPS (already wired in our overlay as opt-in --dtype bf16) | ~50% of remaining activations, ~50% of frozen-teacher fwd | Very low — standard recipe; master weights stay fp32 automatically | Trivial | Generic |
| 3 | Teacher under `inference_mode` + autocast bf16, or precomputed teacher cache | All teacher activations; ~50% of teacher param bytes if stored bf16 | Low (teacher targets get slightly noisier; verify eval metric) | Low | LSD-specific |
| 4 | EMA shadow → CPU (or update every k steps) | ~0.36GB | None | Trivial | Generic |
| 5 | Gradient accumulation (micro-batch 2-4 x N) | Enables effective batch 4-8 at batch-1 activation cost | ~None (keep accumulation in fp32; use `loss/N`) | Trivial | Generic |
| 6 | `PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.0` + `torch.mps.empty_cache()` on OOM-adjacent steps | Removes artificial allocator ceiling; doesn't reduce real usage | None | Env var | MPS-only |
| 7 | Sequence bucketing / sort windows by length | Padding waste, workload-dependent | None | Medium | Generic |
| 8 | Muon momentum buffer in bf16 (store `state["momentum_buffer"]` as bf16, lerp in fp32) | ~0.15GB | Low-moderate, unverified for Muon specifically | Low | Generic, marginal here |
| 9 | `torch.compile` (fusion reduces intermediate tensors) | Modest | None if it compiles | MPS compile support is incomplete — unverified; CUDA path fine | Partial |
| 10 | 8-bit optimizer (bitsandbytes `PagedAdamW8bit`/`AdamW8bit`) | ~0.2GB here (only aux-AdamW params) | Low on CUDA; bitsandbytes MPS backend is unofficial/partial — unverified | Low but low ROI at 90M | CUDA mainly |
| 11 | ZeRO-Offload / CPU-offload of params+grads | On Mac unified memory nearly a no-op (same DRAM); on T4 PCIe-bound slowdown | None | Medium | Skip at 90M params |
| 12 | Adafactor / Lion instead of Muon | Adafactor saves state but commonly hurts quality; Lion ~1 extra buffer vs Muon 1 | Muon already near-minimal — keep it | — | No change recommended |
| 13 | Unsloth library | n/a | n/a | n/a | Not applicable: HF-transformers patcher, Triton/CUDA-only kernels, no MPS; architectural mismatch is structural |
| 14 | fp16 autocast + GradScaler | Same bytes as bf16 | Real risk (underflow, loss-scaling complexity) — do not use; bf16 strictly better here | — | Rejected |
| 15 | Stochastic rounding / Kahan accumulation | n/a | Research-grade; Kahan for grad accumulation cheap insurance but unnecessary at <=8 micro-batches | Low | Optional polish |

## (b) Recommended configuration, 24GB MacBook Air, target effective batch 4-8

Static state stays fp32 (params, grads, Muon momentum, aux-AdamW, EMA-now-on-CPU) ≈ 1.3GB on-device.

1. bf16 autocast on MPS: enabled via `--dtype bf16` in our pilot (already implemented as opt-in). Audit: verify each op in the autocast list; wrap unsupported ops in `autocast(enabled=False)` + `.float()`.
2. `torch.utils.checkpoint.checkpoint(block, x, use_reentrant=False)` around each transformer block in the trainable flow net and any heavy conv res-blocks.
3. Teacher: `torch.inference_mode()` around its forward and let autocast run it in bf16. Best: precompute targets via existing `build_teacher_cache.py`/`teacher_cache.py` so the teacher leaves memory entirely.
4. EMA: store `shadow` tensors on CPU, or update every 4 steps (slightly stale EMA, note in docs).
5. Micro-batch 4 + grad-accum 2 = effective batch 8. No loss scaling needed under bf16-autocast-with-fp32-masters.
6. Env: `PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.0`, optionally `PYTORCH_MPS_LOW_WATERMARK_RATIO=0.8`. `torch.mps.empty_cache()` after checkpoint writes and sample generation.
7. Bucket sampler by window length to cut padding (check existing bucketing first — our dataloader already buckets).
8. On Kaggle T4/L4: same recipe; optionally bitsandbytes 8-bit aux-AdamW; skip checkpointing if memory allows for speed.

Expected result (estimate, unverified): micro-batch 4 under bf16+full checkpointing ≈ well under 8-10GB total footprint, leaving headroom on 24GB. Measure `torch.mps.current_allocated_memory()` per step to confirm.

## (c) Exact mechanisms

- `torch.autocast(device_type="mps", dtype=torch.bfloat16)`; keep softmax, LayerNorm/RMSNorm, loss reduction, log/exp/erf in fp32 — autocast handles norm/softmax, audit the flow-matching loss math.
- `torch.utils.checkpoint.checkpoint(fn, *args, use_reentrant=False)`, `checkpoint_sequential`, `preserve_rng_state=True`.
- `torch.mps.empty_cache()`, `torch.mps.current_allocated_memory()`, `torch.mps.driver_allocated_memory()`, `torch.mps.set_per_process_memory_fraction(f)`.
- Env: `PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.0`, `PYTORCH_MPS_LOW_WATERMARK_RATIO`.
- Optimizer states: `bitsandbytes.optim.AdamW8bit`, `PagedAdamW8bit` (CUDA).
- Muon momentum quantization: edit `state["momentum_buffer"] = torch.zeros_like(g)` (muon.py:143) to bf16.
- Grad accumulation Kahan: fp32 grad buffer + compensation term; only if >~8 micro-steps.
- SDPA backend control: `torch.nn.attention.sdpa_kernel(SDPBackend.MATH)` — on MPS only MATH exists (unverified for torch 2.9).

## (d) Citations

- Micikevicius et al., "Mixed Precision Training", arXiv:1710.03740.
- Kalamkar et al., "A Study of BFLOAT16 for Deep Learning", arXiv:1905.12322.
- Zamirai et al., "Revisiting BFloat16 Training", arXiv:2010.06192 — strongest evidence bf16 ≈ fp32 quality when accumulation stays fp32.
- PyTorch autocast docs: pytorch.org/docs/stable/amp.html; MPS notes incl. watermark ratio: pytorch.org/docs/stable/notes/mps.html.
- `torch.utils.checkpoint` docs; Chen et al., arXiv:1604.06174.
- Muon: github.com/KellerJordan/Muon; Liu et al., arXiv:2502.16982; Polar Express arXiv:2505.16932.
- ZeRO-Offload: Ren et al., arXiv:2101.06840. bitsandbytes: github.com/bitsandbytes-foundation/bitsandbytes (MPS partial/unofficial, unverified).
- Adafactor: Shazeer & Stern, arXiv:1804.04235. Lion: Chen et al., arXiv:2302.06675.
- FlashAttention: Dao et al., arXiv:2205.14135 — CUDA-only.
- Unsloth: docs.unsloth.ai — fused Triton kernels + HF transformers patches; CUDA-first, Apple Silicon training unsupported (unverified for Dec 2026).
- MPS bf16: native compute on M3+; older chips emulate (still saves memory, little speed). Verify on target chip.

## Measured correction (2026-12-24): bf16 batch-4 OOMs on the 24GB Air

The recommended configuration above was an estimate; the first real proof run
measured it false: micro-batch 4 bf16 at 12s clips dies at 28.26GB allocated
("MPS backend out of memory", other allocations dominating — fragmentation
plus activation memory quadratic in sequence length). The proven ceiling is
batch-2 for both dtypes on MPS; accumulation absorbs the difference since
the effective batch is invariant under backend-as-config. The playbook
recommendation is corrected where it is load-bearing: training/runconfig.py
BATCH_CEILINGS now encodes 2 for mps/fp32 and mps/bf16.

## Measured corrections (2026-12-24, es proof run v3)

- **fp32 batch-2 accum-32 trains at 2.17 s/step with peak 2.06 GB** — the training step itself was never the memory problem. Full 30-step proof completed end-to-end on real YODAS es data (final loss 0.648, declining).
- **The actual memory wall is mimi latent precompute**: hardcoded encode batch 32 pads all clips in a chunk to the longest, and the longest-clips tail OOMs a pressured machine at ~28 GiB "other allocations". Patched to encode batch 2 in the fork overlay; latents checkpoint per manifest index so interrupted precomputes resume.
- Latent files are keyed by manifest index (`latents/{mimi_hash}/{stem}_{idx:08d}.safetensors`), NOT content hash: reuse across consume re-runs is only valid when row order is byte-identical (verified by comparing paths+durations before copying).
- bf16 batch-4 and even bf16 batch-2 OOM identically in precompute — dtype and training batch size are irrelevant to the precompute wall.

## bf16 on MPS: measured dead end (2026-12-25)

es-mps-bf16probe vs es-mps-proof-v3 (identical 30-step config, seed 1234): final loss 0.6545 vs 0.648 — bf16 is numerically fine on this stack. But median step time 5.75 s vs 2.17 s fp32 — bf16 is 2.7x SLOWER on the M4 Air's MPS (bf16 emulation penalty), while the memory ceiling is unchanged (micro-batch 2 either way, since activation memory at 12 s clips dominates and even bf16 batch-4 OOMs). No upside remains: fp32 is the training dtype on MPS, full stop. bf16 stays a CUDA-tier knob.
