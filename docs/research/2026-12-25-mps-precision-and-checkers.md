# MPS reduced precision + static checkers: exploration results

Date: 2026-12-25. Trigger: user notes asking (1) how bf16 / mixed precision (int8, e4m3, e5m2) or integer precision could work on MPS with comparable quality, (2) whether sigilco/pyscriptc and/or pyrefly/pyright/mypy harden the codebase.

## Reduced precision on MPS

Matmul microbenchmark (512x512, M4 Air MPS, torch 2.9.1):

| dtype | GFLOPS | verdict |
|---|---|---|
| fp32 | 380 | reference |
| fp16 | 420 | fastest matmul on this GPU |
| bf16 | 281 | slower than fp32 even at matmul |
| fp8 e4m3/e5m2 | n/a | `unsupported operand type` — torch has no float8 matmul outside CUDA/Hopper; dead on MPS |
| int8 | "works" | but accumulates into int8 output — numerically invalid for training; int8 stays an inference-artifact lever (quant.py), never a training dtype |

The bf16 training anomaly: es-mps-bf16probe measured 2.7x slower steps than fp32, yet bf16 matmul is only mildly slower — so the slowdown lives in non-matmul fallback ops inside the autocast region, OR the measurement was inflated by machine contention (two foreign jobs were hammering the GPU; the fp32 baseline was measured quieter). Controlled back-to-back fp32/bf16/fp16 20-step probes are queued (jobs 632/633) to settle it. Either way the memory ceiling is unchanged (micro-batch 2 for both dtypes, measured), so the upside under test is step speed only.

The fp16 question is reopened on evidence grounds: the project's fp16 rejection (playbook row 14: underflow risk, bf16 strictly better) is a literature prior, and fp16 is the FASTEST matmul dtype measured on this GPU while bf16 is the slowest. Probe 633 measures fp16 loss-curve agreement against the fp32 reference at proof scale; if it matches within seed noise the prior gets revised, if it underflows or diverges the rejection becomes measured. Note the stakes are modest either way: batch-2 steps are overhead-dominated, so even perfect matmul speedup moves step time fractionally.

Honest bottom line for training speed on MPS: the binding constraint is not dtype but the memory-driven micro-batch ceiling of 2 at 12 s clips (activation memory quadratic in sequence length). The levers that would actually move training throughput are sequence-length curriculum (shorter clips early), activation checkpointing, or venue — not precision.

## pyscriptc as a checker/compiler

Verdict: not useful for tiny-tts, confirming the user's prior. Even `training/runconfig.py` — a leaf module with no torch — fails compilation with PS2002 fences: typing Literal aliases are annotation-only lowering inputs, and pydantic (the module's validation backbone) is outside the supported subset. The PSxxxx diagnostics are compile-subset fences, not correctness checks: they answer "can this compile to native", not "is this code right". For an ML codebase whose core dependencies (torch, numpy, moshi) will never enter the native subset, pyscriptc has no checking value here. It would only matter if a pure-python CLI artifact (e.g. a future ttseval distribution) ever wanted native compilation — parked.

## Type checkers on training/

Raw baseline: pyright 223 errors, pyrefly 15 (basic preset). Inspection of pyright's top findings shows the bulk is noise from the codebase's deliberate dynamic patterns: the fork module overlay (SimpleNamespace-typed modules), optional member access on typed-None returns, and import resolution inside the venv. The one candidate true positive (`Path` "not defined" in yodasprep) was a false positive — the import exists function-locally ahead of the use, and the flagged annotation is stringified by `from __future__ import annotations`.

Adoption recommendation: pyrefly with a scoped config as a CI ratchet, not pyright-strict. The value is regression-proofing leaf logic (consume, realign, shardprep — the modules where the infinite-loop class of bug lives) rather than annotating the dynamic overlay glue. Low cost: one config file, one CI line, error-count ratchet. Not urgent; queued behind the training deliverable.

## What this changes

1. fp32 stays the MPS training dtype unless probe 633 produces an fp16 surprise; bf16 is confirmed slow regardless of numerics.
2. fp8/int8 training precision: closed, impossible on this hardware/torch combination.
3. No compiler adoption; optional pyrefly ratchet recorded in the backlog.
