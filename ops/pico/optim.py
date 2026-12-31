"""Optimizer construction with a measured fast path.

`AdamW(fused=True)` is the one solid speed win measured on the real Kitten Pico
training step on Apple Silicon: the optimizer itself goes from 46.99 ms to
16.14 ms at the real four-group configuration, a 2.9x speedup on the optimizer
and 31 ms saved per step. The honest end-to-end figure is 1.028x, measured
through the CLI with the order alternated and repeated, on a step of roughly
1400 ms. An earlier in-process measurement claimed 1.18x; that was warmup
contamination, not a real effect, and the trap is recorded in the evidence doc.

It was verified to support the four parameter groups with distinct learning
rates and weight decay that `ops/pico/train.py` uses, to be numerically
equivalent to the `foreach` path over 30 steps at a max parameter divergence
of 7.153e-06, to work together with `torch.amp.GradScaler` for the CUDA fp16
path, and to work on CPU, so one code path serves every backend.

The fused path is chosen by capability detection rather than by a bare
try/except, because a silent fallback would hide a real error and would make
the recorded backend of a run ambiguous. The choice is recorded in the run's
`start` event.

Evidence: docs/research/2026-12-28-device-speed-and-memory-plan.md
"""
from __future__ import annotations

import os

import torch

__all__ = ["FUSED_ADAMW_SUPPORTED", "build_adamw", "optimizer_backend"]

# A kill-switch, for A/B measurement and for working around a broken torch
# build without editing code. Any non-empty value other than "0" disables the
# fused path. Recorded in the run's start event through optimizer_backend().
DISABLE_ENV = "PICO_DISABLE_FUSED_ADAMW"


def _disabled() -> bool:
    v = os.environ.get(DISABLE_ENV, "")
    return v not in ("", "0")


def _fused_adamw_supported() -> bool:
    """Whether this torch build can construct a fused AdamW.

    The fused implementation is a compiled extension that is not present in
    every build. Probe it once with a tiny parameter on the default device,
    which is cheap and does not depend on the caller's tensors.
    """
    if _disabled():
        return False
    try:
        p = torch.nn.Parameter(torch.zeros(1))
        opt = torch.optim.AdamW([p], lr=1e-3, fused=True)
        p.grad = torch.zeros_like(p)
        opt.step()
        return True
    except Exception:
        return False


FUSED_ADAMW_SUPPORTED = _fused_adamw_supported()


def build_adamw(*args, **kwargs):
    """Build an AdamW, using the fused implementation when it is supported.

    The caller keeps ownership of the learning rate, weight decay and betas.
    Only the `fused` flag is decided here, and only when the caller did not
    already express a preference.
    """
    if "fused" not in kwargs and FUSED_ADAMW_SUPPORTED:
        kwargs["fused"] = True
    return torch.optim.AdamW(*args, **kwargs)


def optimizer_backend() -> str:
    """Which optimizer implementation this process will use.

    Recorded in the run's `start` event so that a run's speed numbers can be
    tied to the implementation that produced them.
    """
    return "adamw-fused" if FUSED_ADAMW_SUPPORTED else "adamw-default"
