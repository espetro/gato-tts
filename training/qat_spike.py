"""QAT-from-scratch spike: does int4 fake-quant stall our flow head, and why.

Implements Gates 1 and 2 of `docs/research/2026-12-23-qat-from-scratch-proof.md`.

Gate 1 (Muon sanity): is Muon's orthogonalization of straight-through gradients
well-behaved under weight-only fake-quant? Compares Muon vs AdamW, fp vs int4.
Gate 2 (schedule + mechanism): does int4 fake-quant from step 0 stall relative
to an fp warmup, and if it stalls, is the cause the documented TerDiT
mechanism (an unnormalized adaLN modulation path inflating activations) rather
than a generic optimizer failure?

The flow head under test is the REAL fork `SimpleMLPAdaLN`, not a stand-in,
because the whole question is whether TerDiT's failure shape is present in
*our* architecture. The fake-quant format matches `training/sizecheck.py`:
symmetric per-output-row int4, fp16 scale per row, two values per byte.

The synthetic task is a deterministic teacher: the target velocity is a fixed
linear map of the conditioning and the noisy latent, so the loss has a real
floor and the network must actually learn something. Noise is pre-drawn and
fixed so every arm sees identical inputs.

This module trains on synthetic latents and reports optimization diagnostics.
It writes no evaluation scores (AGENTS.md rule 1): it is a measurement probe,
not a quality evaluation. Quality claims come from `eval/ttseval` only.

Usage:
    .venv/bin/python -m training.qat_spike --device mps --gate 1
    .venv/bin/python -m training.qat_spike --device mps --gate 2
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

FORK_ENV = "POCKET_TTS_FORK"
DEFAULT_FORK_CACHE = Path.home() / ".cache" / "tiny-tts" / "pocket-tts-fork"

# Keep-list per scope: which Linear layers stay in full precision.
# - "protect": front-ends only (input projection, final output head).
# - "body": front-ends plus the adaLN modulation path (BitTTS-style protected
#   front-ends; leaves the transformer body quantized).
# - "all": nothing protected; the adaLN path is quantized too. This is the
#   scope in which the TerDiT activation-inflation mechanism can appear.
SCOPES = ("protect", "body", "all")


# ---------------------------------------------------------------------------
# fake-quant: symmetric per-output-row int4, matching training/sizecheck.py
# ---------------------------------------------------------------------------


class FakeQuantInt4Row(nn.Module):
    """Weight-only int4 fake-quant with straight-through estimator.

    Format parity with `training/sizecheck.py`: symmetric per-output-row
    quantization with one fp16 scale per output row. The scale comes from the
    row's max absolute value, which is how the packer derives its scale, so
    the training-time noise matches the deployment-time grid.

    The scale is NOT backpropagated (full STE, equivalent to
    `stop_gradient_scale=True` in Rybakov et al. 2023). LSQ-style learned
    step sizes are a separate option we do not exercise here.
    """

    def __init__(self, bits: int = 4):
        super().__init__()
        if bits != 4:
            raise ValueError("only int4 is exercised")
        self.bits = bits
        self.qmax = 2 ** (bits - 1) - 1  # 7
        self.qmin = -(2 ** (bits - 1))  # -8

    def forward(self, weight: torch.Tensor) -> torch.Tensor:
        if weight.ndim != 2:
            raise ValueError(f"expected 2D weight, got {tuple(weight.shape)}")
        absmax = weight.abs().amax(dim=1, keepdim=True).clamp_min(1e-12)
        scale = absmax / self.qmax
        q = torch.round(weight / scale).clamp(self.qmin, self.qmax)
        deq = q * scale
        # Straight-through estimator: forward uses deq, backward is identity.
        return weight + (deq - weight).detach()

    def relative_error(self, weight: torch.Tensor) -> float:
        with torch.no_grad():
            deq = self.forward(weight)
            denom = weight.abs().mean().clamp_min(1e-12)
            return float((weight - deq).abs().mean() / denom)


class QuantLinear(nn.Module):
    """Linear with int4 fake-quant on its weight, STE backward."""

    def __init__(self, linear: nn.Linear, bits: int = 4):
        super().__init__()
        self.in_features = linear.in_features
        self.out_features = linear.out_features
        self.bias = linear.bias
        # Share, not clone: no RNG consumption, so every arm starts from
        # identical weights and optimizer state.
        self.weight = linear.weight
        self.fq = FakeQuantInt4Row(bits=bits)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        deq = self.fq(self.weight)
        return F.linear(x, deq, self.bias)


class FakeQuantLinear(nn.Module):
    """Linear whose weight fake-quantization can be toggled mid-run.

    Used for the warmup arm: the module is installed from step 0 (so the
    parameter set and optimizer state are identical across the schedule) but
    `enabled=False` keeps the forward in full precision until the switch.
    """

    def __init__(self, linear: nn.Linear, bits: int = 4):
        super().__init__()
        self.in_features = linear.in_features
        self.out_features = linear.out_features
        self.bias = linear.bias
        self.weight = linear.weight
        self.fq = FakeQuantInt4Row(bits=bits)
        self.enabled = True

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = self.fq(self.weight) if self.enabled else self.weight
        return F.linear(x, w, self.bias)


def set_quant_enabled(model: nn.Module, enabled: bool) -> int:
    count = 0
    for m in model.modules():
        if isinstance(m, FakeQuantLinear):
            m.enabled = enabled
            count += 1
    return count


def install_fake_quant(
    module: nn.Module, skip: tuple[str, ...] = (), bits: int = 4, enabled: bool = True
) -> list[str]:
    """Replace nn.Linear submodules with toggleable FakeQuantLinear."""
    replaced: list[str] = []
    for name, child in list(module.named_modules()):
        for attr, sub in list(child.named_children()):
            if not isinstance(sub, nn.Linear):
                continue
            full = f"{name}.{attr}" if name else attr
            if any(s in full for s in skip):
                continue
            new = FakeQuantLinear(sub, bits=bits)
            new.enabled = enabled
            setattr(child, attr, new)
            replaced.append(full)
    return replaced


def _skip_for_scope(scope: str) -> tuple[str, ...]:
    if scope == "protect":
        return ("input_proj", "final_layer.linear")
    if scope == "body":
        return ("input_proj", "final_layer.linear", "adaLN_modulation")
    if scope == "all":
        return ()
    raise ValueError(scope)


def replace_linears_with_quant(
    module: nn.Module, skip: tuple[str, ...] = (), bits: int = 4
) -> list[str]:
    """Replace nn.Linear submodules with QuantLinear. Returns replaced names."""
    replaced: list[str] = []
    for name, child in list(module.named_modules()):
        for attr, sub in list(child.named_children()):
            if not isinstance(sub, nn.Linear):
                continue
            full = f"{name}.{attr}" if name else attr
            if any(s in full for s in skip):
                continue
            setattr(child, attr, QuantLinear(sub, bits=bits))
            replaced.append(full)
    return replaced


def quant_relative_error(model: nn.Module) -> float:
    """Mean relative weight error across all fake-quantized layers."""
    errs = [
        m.fq.relative_error(m.weight)
        for m in model.modules()
        if isinstance(m, FakeQuantLinear)
    ]
    return sum(errs) / len(errs) if errs else 0.0


def quant_enabled(model: nn.Module) -> bool:
    """Whether any fake-quant layer is currently active."""
    for m in model.modules():
        if isinstance(m, FakeQuantLinear):
            return m.enabled
    return False


# ---------------------------------------------------------------------------
# the real fork flow head
# ---------------------------------------------------------------------------


def load_fork(fork: str | None = None) -> Path:
    path = Path(fork or DEFAULT_FORK_CACHE)
    if not path.exists():
        raise SystemExit(
            f"fork not found at {path}; set {FORK_ENV} or clone pocket-tts there"
        )
    # Overlay layout: the fork owns a top-level `training` package, so its
    # root must be first on sys.path (decisions.md:17).
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))
    return path


def build_flow_head(fork: Path, dim: int, depth: int):
    """Instantiate the fork's SimpleMLPAdaLN at the given width/depth."""
    if str(fork) not in sys.path:
        sys.path.insert(0, str(fork))
    from pocket_tts.modules.mlp import SimpleMLPAdaLN

    return SimpleMLPAdaLN(
        in_channels=dim,
        model_channels=dim,
        out_channels=dim,
        cond_channels=dim,
        num_res_blocks=depth,
        num_time_conds=2,
    )


class AdaLNFix(nn.Module):
    """TerDiT's remedy: RMSNorm after the adaLN modulation MLP.

    Wraps a block's `adaLN_modulation` output in an RMSNorm so the shift,
    scale and gate chunks have controlled magnitude. Used only to test
    whether the TerDiT mechanism is what stalls our from-scratch arm.
    """

    def __init__(self, dim: int):
        super().__init__()
        self.norm = nn.RMSNorm(dim)


def apply_adaln_fix(head: nn.Module) -> int:
    """Insert an RMSNorm after each block's adaLN modulation output."""
    from pocket_tts.modules.mlp import RMSNorm

    count = 0
    for block in head.res_blocks:
        mod = block.adaLN_modulation
        original_forward = mod.forward

        def make(mod=mod, original_forward=original_forward):
            def forward(y):
                out = original_forward(y)
                return RMSNorm(out.shape[-1])(out)

            return forward

        mod.forward = make()  # type: ignore[method-assign]
        count += 1
    return count


class AdaLNProbe:
    """Capture adaLN modulation magnitudes and residual activation RMS.

    TerDiT's failure mode is an unnormalized adaLN path whose output scale
    inflates activations and stalls convergence. This probe measures exactly
    that: the shift/scale/gate chunk magnitudes and the activation RMS through
    the flow head.
    """

    def __init__(self):
        self.records: list[dict[str, float]] = []

    @staticmethod
    def _rms(t: torch.Tensor) -> float:
        return float(t.detach().float().pow(2).mean().sqrt())

    def attach(self, head: nn.Module) -> None:
        for name, block in head.res_blocks.named_children():
            block.register_forward_hook(self._make_hook(f"resblock.{name}"))

    def _make_hook(self, prefix: str):
        def hook(module, args, output):
            y = args[1]
            with torch.no_grad():
                mod = module.adaLN_modulation(y)
                shift, scale, gate = mod.chunk(3, dim=-1)
                rec = {
                    "layer": prefix,
                    "shift_rms": self._rms(shift),
                    "scale_rms": self._rms(scale),
                    "gate_rms": self._rms(gate),
                    "mod_rms": self._rms(mod),
                    "out_rms": self._rms(output),
                }
            self.records.append(rec)

        return hook

    def summary(self) -> dict[str, float]:
        if not self.records:
            return {}
        keys = ["shift_rms", "scale_rms", "gate_rms", "mod_rms", "out_rms"]
        return {
            f"{k}_mean": sum(r[k] for r in self.records) / len(self.records)
            for k in keys
        } | {
            f"{k}_max": max(r[k] for r in self.records)
            for k in keys
        }


# ---------------------------------------------------------------------------
# synthetic task with a deterministic teacher
# ---------------------------------------------------------------------------


class SyntheticFlowData:
    """Synthetic generalization task: a deterministic teacher over fresh inputs.

    Shape contract follows the fork: the flow head is PER-FRAME. The
    transformer owns the sequence; the head receives one row per frame.

    The target velocity is a fixed linear map of the conditioning and the
    noisy latent, so there is real signal to learn and the loss has a floor
    well above zero. The teacher weights are shared between the train and
    held-out splits, so held-out loss measures generalization, not memorization
    of one batch.

    Each epoch resamples the train split with a fresh generator, so the arms
    see different data every epoch (as in real training) while remaining
    reproducible from the run seed.
    """

    def __init__(
        self,
        frames: int,
        dim: int,
        seed: int = 0,
        device: torch.device = torch.device("cpu"),
        heldout_frames: int | None = None,
    ):
        g = torch.Generator().manual_seed(seed)
        # The teacher: target velocity is a fixed linear function of cond
        # and the noisy point. Deterministic and learnable.
        w_cond = torch.randn(dim, dim, generator=g) / math.sqrt(dim)
        w_lat = torch.randn(dim, dim, generator=g) / math.sqrt(dim)
        self.w_cond = w_cond.to(device)
        self.w_lat = w_lat.to(device)
        self.dim = dim
        self.frames = frames
        self.device = device
        self.seed = seed
        self.epoch = 0
        self.heldout_frames = heldout_frames or frames
        self._train = self._draw(frames, seed + 1000)
        self._heldout = self._draw(self.heldout_frames, seed + 2000)

    def _draw(self, frames: int, seed: int):
        g = torch.Generator().manual_seed(seed)
        latents = torch.randn(frames, self.dim, generator=g).to(self.device)
        cond = torch.randn(frames, self.dim, generator=g).to(self.device)
        noise = torch.randn(frames, self.dim, generator=g).to(self.device)
        t0 = torch.rand(frames, 1, generator=g).to(self.device)
        t1 = torch.rand(frames, 1, generator=g).to(self.device)
        x_t = (1.0 - t0) * noise + t0 * latents
        target = cond @ self.w_cond + x_t @ self.w_lat
        return (t0, t1, cond, x_t, target)

    def next_train_batch(self):
        """Fresh train batch each epoch, reproducible from (seed, epoch)."""
        self._train = self._draw(self.frames, self.seed + 1000 + self.epoch)
        self.epoch += 1
        return self._train

    def train_batch(self):
        return self._train

    def heldout_batch(self):
        return self._heldout

    def batch(self):
        return self.train_batch()


def flow_loss_step(head: nn.Module, t0, t1, cond, x_t, target):
    """LSD-shaped loss on the fork flow head.

    `cond` is [N, cond_channels]; `x_t` is [N, in_channels]; t0/t1 are
    [N, 1]. The head returns [N, out_channels], the velocity prediction.
    """
    pred = head(cond, t0, t1, x_t)
    return F.mse_loss(pred, target)


# ---------------------------------------------------------------------------
# optimizers
# ---------------------------------------------------------------------------


def _load_muon_class(fork: Path):
    """Import the fork's Muon optimizer by file path.

    The fork owns a top-level `training` package, which collides with this
    project's own `training` package in sys.modules. Loading by path avoids
    the collision entirely.
    """
    import importlib.util

    path = fork / "training" / "modules" / "muon.py"
    spec = importlib.util.spec_from_file_location("_fork_muon", path)
    if spec is None or spec.loader is None:
        raise SystemExit(f"cannot load fork muon from {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.MuonWithAuxAdam


def build_muon(model: nn.Module, lr: float, fork: Path) -> torch.optim.Optimizer:
    """Muon on 2D weights, AdamW elsewhere, mirroring the fork's grouping."""
    MuonWithAuxAdam = _load_muon_class(fork)

    muon_params, rest = [], []
    for p in model.parameters():
        if not p.requires_grad:
            continue
        (muon_params if p.ndim == 2 else rest).append(p)
    groups: list[dict[str, Any]] = []
    if muon_params:
        groups.append(
            {
                "params": muon_params,
                "use_muon": True,
                "lr": lr,
                "momentum": 0.95,
                "polar_steps": 6,
                "weight_decay": 0.01,
                "split_sizes": None,
                "rms_match": False,
            }
        )
    if rest:
        groups.append(
            {
                "params": rest,
                "use_muon": False,
                "lr": 2e-4,
                "betas": (0.9, 0.95),
                "eps": 1e-8,
                "weight_decay": 0.1,
            }
        )
    return MuonWithAuxAdam(groups)


def build_adamw(model: nn.Module, lr: float) -> torch.optim.Optimizer:
    return torch.optim.AdamW(model.parameters(), lr=lr, betas=(0.9, 0.95), weight_decay=0.01)


# ---------------------------------------------------------------------------
# training loop with diagnostics
# ---------------------------------------------------------------------------


@dataclass
class ArmResult:
    name: str
    optimizer: str
    quant: str
    scope: str
    steps: int
    loss_curve: list[float] = field(default_factory=list)
    update_norm: list[float] = field(default_factory=list)
    grad_norm: list[float] = field(default_factory=list)
    ada: dict[str, float] = field(default_factory=dict)
    quant_rel_err: float = 0.0
    quant_active: bool = False
    heldout_loss: float = 0.0
    final_loss: float = 0.0
    initial_loss: float = 0.0
    seconds: float = 0.0
    steps_per_sec: float = 0.0
    diverged: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "optimizer": self.optimizer,
            "quant": self.quant,
            "scope": self.scope,
            "steps": self.steps,
            "initial_loss": self.initial_loss,
            "final_loss": self.final_loss,
            "loss_curve": [round(x, 6) for x in self.loss_curve],
            "update_norm_mean": (
                sum(self.update_norm) / len(self.update_norm) if self.update_norm else 0.0
            ),
            "update_norm_max": max(self.update_norm) if self.update_norm else 0.0,
            "grad_norm_mean": (
                sum(self.grad_norm) / len(self.grad_norm) if self.grad_norm else 0.0
            ),
            "grad_norm_first10": [round(x, 6) for x in self.grad_norm[:10]],
            "ada": self.ada,
            "quant_rel_err": self.quant_rel_err,
            "quant_active": self.quant_active,
            "heldout_loss": self.heldout_loss,
            "seconds": self.seconds,
            "steps_per_sec": self.steps_per_sec,
            "diverged": self.diverged,
        }


def run_arm(
    name: str,
    optimizer: str,
    quant: str,
    scope: str,
    steps: int,
    dim: int,
    depth: int,
    frames: int,
    device: torch.device,
    warmup_frac: float = 0.0,
    seed: int = 0,
    log_every: int = 25,
    adaln_fix: bool = False,
    steps_per_epoch: int = 50,
) -> ArmResult:
    """Train one arm and collect diagnostics.

    `warmup_frac` > 0: train in fp for that fraction of steps, then switch the
    weights to int4 fake-quant for the remainder (Arm A).
    `warmup_frac` == 0: int4 fake-quant from step 0 (Arm B).
    """
    torch.manual_seed(seed)
    fork = load_fork()
    head = build_flow_head(fork, dim, depth).to(device)
    probe = AdaLNProbe()
    probe.attach(head)

    skip = _skip_for_scope(scope)
    if quant == "int4":
        # Install the toggleable quantizer from step 0 so the parameter set,
        # the optimizer state and the weight initialization are identical
        # across the schedule arms. The warmup arm simply keeps it disabled
        # until the switch point.
        install_fake_quant(
            head, skip=skip, enabled=(warmup_frac == 0.0)
        )
    elif quant != "fp":
        raise ValueError(quant)

    if adaln_fix:
        apply_adaln_fix(head)

    opt = (
        build_muon(head, lr=0.02, fork=fork)
        if optimizer == "muon"
        else build_adamw(head, lr=2e-4)
    )
    data = SyntheticFlowData(frames, dim, seed=seed, device=device)
    probe.records.clear()

    res = ArmResult(
        name=name, optimizer=optimizer, quant=quant, scope=scope, steps=steps
    )
    switch_step = int(steps * warmup_frac) if warmup_frac > 0 else None

    t_start = time.time()
    for step in range(steps):
        if switch_step is not None and step == switch_step:
            # Switch the forward from fp to int4 fake-quant (Arm A).
            set_quant_enabled(head, True)
            probe.records.clear()

        # Fresh train batch every epoch so the arms generalize rather than
        # memorize one fixed batch. Reproducible from (seed, epoch).
        if step % steps_per_epoch == 0:
            data.next_train_batch()

        t0, t1, cond, x_t, target = data.batch()
        opt.zero_grad(set_to_none=True)
        loss = flow_loss_step(head, t0, t1, cond, x_t, target)
        loss.backward()

        grad_sq = sum(
            float(p.grad.detach().float().pow(2).sum())
            for p in head.parameters()
            if p.grad is not None
        )
        grad_norm = math.sqrt(grad_sq)

        prev = [p.detach().clone() for p in head.parameters() if p.requires_grad]
        opt.step()
        with torch.no_grad():
            upd_sq = 0.0
            for p, old in zip(
                [p for p in head.parameters() if p.requires_grad], prev
            ):
                upd_sq += float((p.detach().float() - old.float()).pow(2).sum())
            upd = math.sqrt(upd_sq)

        res.grad_norm.append(grad_norm)
        res.update_norm.append(upd)
        if step % log_every == 0 or step == steps - 1:
            res.loss_curve.append(float(loss.detach()))
        if not math.isfinite(float(loss.detach())):
            res.diverged = True
            break

    res.seconds = time.time() - t_start
    res.steps_per_sec = (len(res.grad_norm) / res.seconds) if res.seconds else 0.0
    res.final_loss = res.loss_curve[-1] if res.loss_curve else 0.0
    res.initial_loss = res.loss_curve[0] if res.loss_curve else 0.0
    res.ada = probe.summary()
    res.quant_rel_err = quant_relative_error(head)
    res.quant_active = quant_enabled(head)
    # Held-out generalization loss, measured with the arm's final
    # quantization setting (so a warmup arm is evaluated as it deploys).
    with torch.no_grad():
        ho = data.heldout_batch()
        res.heldout_loss = float(
            flow_loss_step(head, ho[0], ho[1], ho[2], ho[3], ho[4])
        )
    return res


# ---------------------------------------------------------------------------
# gates
# ---------------------------------------------------------------------------


def _fmt(r: ArmResult) -> str:
    return (
        f"init={r.initial_loss:.4f} final={r.final_loss:.4f} "
        f"upd_mean={sum(r.update_norm)/max(len(r.update_norm),1):.3e} "
        f"grad_mean={sum(r.grad_norm)/max(len(r.grad_norm),1):.3e} "
        f"qerr={r.quant_rel_err:.4f} qactive={r.quant_active} "
        f"ho={r.heldout_loss:.5f} "
        f"ada_out_rms={r.ada.get('out_rms_mean', 0):.4f} "
        f"ada_mod_rms={r.ada.get('mod_rms_mean', 0):.4f} "
        f"{r.steps_per_sec:.2f} steps/s"
    )


def gate1(args) -> list[ArmResult]:
    """Muon vs AdamW, fp vs int4, same steps. Is Muon+STE well-behaved?"""
    arms = [
        ("muon-fp", "muon", "fp", "body"),
        ("muon-int4", "muon", "int4", "body"),
        ("adamw-fp", "adamw", "fp", "body"),
        ("adamw-int4", "adamw", "int4", "body"),
    ]
    results = []
    for name, opt, quant, scope in arms:
        r = run_arm(
            name=name, optimizer=opt, quant=quant, scope=scope,
            steps=args.steps, dim=args.dim, depth=args.depth, frames=args.frames,
            device=args.device, seed=args.seed,
        )
        results.append(r)
        print(f"[gate1] {name:12s} {_fmt(r)}", flush=True)
    return results


def gate2(args) -> list[ArmResult]:
    """From-scratch int4 (Arm B) vs 20% fp warmup then int4 (Arm A).

    Scope `body` keeps the adaLN path in fp (the protected configuration);
    scope `all` quantizes it too, which is the configuration in which the
    TerDiT activation-inflation mechanism can appear. The `all` + adaln_fix
    arm tests TerDiT's documented remedy.
    """
    arms = [
        ("armC-fp-only", "muon", "fp", "body", 0.0, False),
        ("armA-int4-warm20-body", "muon", "int4", "body", 0.2, False),
        ("armB-int4-scratch-body", "muon", "int4", "body", 0.0, False),
        ("armB-int4-scratch-all", "muon", "int4", "all", 0.0, False),
        ("armB-int4-scratch-all-fix", "muon", "int4", "all", 0.0, True),
    ]
    results = []
    for name, opt, quant, scope, warm, fix in arms:
        r = run_arm(
            name=name, optimizer=opt, quant=quant, scope=scope,
            steps=args.steps, dim=args.dim, depth=args.depth, frames=args.frames,
            device=args.device, warmup_frac=warm, seed=args.seed, adaln_fix=fix,
        )
        results.append(r)
        print(f"[gate2] {name:26s} {_fmt(r)}", flush=True)
    return results


# ---------------------------------------------------------------------------
# entry point
# ---------------------------------------------------------------------------


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device", default="mps", choices=["mps", "cpu"])
    p.add_argument("--gate", type=int, default=1, choices=[1, 2])
    p.add_argument("--steps", type=int, default=300)
    p.add_argument("--dim", type=int, default=256)
    p.add_argument("--depth", type=int, default=4)
    p.add_argument("--frames", type=int, default=512)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default=None, help="write JSON results here")
    p.add_argument("--fork", default=None)
    return p.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    if args.fork:
        import os

        os.environ[FORK_ENV] = args.fork
    args.device = torch.device(args.device)
    if args.device.type == "mps" and not torch.backends.mps.is_available():
        print("MPS unavailable", file=sys.stderr)
        return 2

    print(
        f"device={args.device} dim={args.dim} depth={args.depth} "
        f"steps={args.steps} frames={args.frames} seed={args.seed}",
        flush=True,
    )
    results = gate1(args) if args.gate == 1 else gate2(args)
    payload = {
        "gate": args.gate,
        "args": {k: str(v) for k, v in vars(args).items()},
        "arms": [r.to_dict() for r in results],
    }
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(payload, indent=2))
        print(f"wrote {args.out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
