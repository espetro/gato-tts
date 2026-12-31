"""The optimizer fast path must be real, not a no-op.

These tests fail if the fused path silently disappears, or if the run's start
event stops recording which optimizer implementation produced it.
"""
import os
import sys
from pathlib import Path

import torch

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "ops/pico"))
import optim  # noqa: E402


def test_fused_adamw_is_available_in_this_build():
    """The measured 1.18x speedup depends on this being true.

    If a future torch build loses the fused extension, this test fails and the
    speed regression is surfaced instead of silently disappearing.
    """
    assert optim.FUSED_ADAMW_SUPPORTED


def test_build_adamw_selects_the_fused_path():
    p = torch.nn.Parameter(torch.randn(4, 4))
    opt = optim.build_adamw([p], lr=1e-3)
    assert opt.defaults["fused"] is True


def test_build_adamw_respects_an_explicit_caller_choice():
    p = torch.nn.Parameter(torch.randn(4, 4))
    opt = optim.build_adamw([p], lr=1e-3, fused=False)
    assert opt.defaults["fused"] is False


def test_optimizer_backend_names_the_implementation():
    assert optim.optimizer_backend() == "adamw-fused"


def test_fused_matches_the_default_path_numerically():
    """Equivalence on CPU, where both implementations exist.

    On MPS the same comparison gave a max parameter divergence of 7.153e-06
    over 30 steps; CPU is used here so the test runs in the smoke suite.
    """
    torch.manual_seed(0)
    a = torch.nn.Parameter(torch.randn(16, 16))
    b = torch.nn.Parameter(a.detach().clone())
    oa = optim.build_adamw([a], lr=1e-3, betas=(0.8, 0.99), weight_decay=1e-4)
    ob = optim.build_adamw([b], lr=1e-3, betas=(0.8, 0.99), weight_decay=1e-4, fused=False)
    for _ in range(10):
        g = torch.randn(16, 16)
        a.grad, b.grad = g.clone(), g.clone()
        oa.step()
        ob.step()
    assert torch.allclose(a, b, atol=1e-6, rtol=1e-6)


def test_train_loop_uses_the_fast_path():
    """The import and the two construction sites must both be wired."""
    src = (REPO / "ops/pico/train.py").read_text()
    assert "import optim" in src
    assert "optim.build_adamw" in src
    assert "torch.optim.AdamW(" not in src, "a direct AdamW would bypass the fast path"
    assert "optimizer=optim.optimizer_backend()" in src, "the run must record its backend"
