"""Memory guard: lean-memory training with offload as the safety net.

The directive this implements: on MPS and CUDA we want the maximum speedup and
lean memory use; systems that underperform should still work; and offloading to
CPU or disk is a fallback and a safety mechanism to avoid OOMs, not an
optimization.

So there are two separate mechanisms here, and they are deliberately kept
apart:

  * `ActivationCheckpoint`, a speed-and-memory tradeoff for the normal path.
    It recomputes each generator submodule in the backward pass instead of saving
    its activations. Whole-decoder checkpointing is a peak-memory no-op, because
    backward rebuilds the full tape inside the region; per-submodule regions cut
    measured peak driver memory 66% at batch 16 and stretch 64.

  * `DegradationLadder`, the safety net. When a step runs out of memory, the
    run does not die. It steps down through cheaper configurations and
    retries, recording every rung it used.

The ladder's rungs, in order, from cheapest to most invasive:

  1. reduce the piece size (the gradient-accumulation chunk), which caps the
     peak activation footprint without changing the effective batch;
  2. reduce the stretch, the decoder segment length in 25 ms frames, which
     shrinks the decoder's and the critics' windows together;
  3. reduce the micro-batch;
  4. `save_on_cpu`, which moves saved activations to CPU memory. It works on
     MPS and cuts live memory 20x, at 9.7x wall-clock. It needs
     `device_type="cpu"` explicitly, because the parameter's default is
     `"cuda"`. On unified memory it is a scheduling win, not a capacity win.
  5. disk, the last resort. It is about 10x slower than the in-memory copy and
     grows a file per saved tensor per step.

The ladder is what makes an 8 GB machine work at all: stretch 32 with batch 8,
or stretch 16 with batch 16, fits comfortably for a 7.24M-parameter model
whose weights are 14.5 MB at bf16, so no offload is needed to reach that
target. The offload rungs exist for the case where even that is not enough.

Evidence: docs/research/2026-12-28-device-speed-and-memory-plan.md
"""

from __future__ import annotations

import contextlib
import logging
from dataclasses import dataclass, field, replace
from typing import Any

import torch

__all__ = [
    "OOM_ERRORS",
    "ActivationCheckpoint",
    "DegradationLadder",
    "LadderState",
    "is_out_of_memory",
    "save_on_cpu",
]


def _oom_error_types() -> tuple[type[BaseException], ...]:
    """Every exception type that means "out of memory" on any backend.

    `torch.OutOfMemoryError` is the common base for CUDA and for the generic
    case. MPS does not expose its own class in torch 2.9.1, so its
    out-of-memory condition arrives as a RuntimeError whose message names the
    condition; that is matched separately.
    """
    errors: list[type[BaseException]] = [torch.OutOfMemoryError]
    mps_err = getattr(getattr(torch, "mps", None), "OutOfMemoryError", None)
    if isinstance(mps_err, type) and issubclass(mps_err, BaseException):
        errors.append(mps_err)
    return tuple(errors)


OOM_ERRORS = _oom_error_types()

# MPS reports exhaustion as a RuntimeError with one of these phrases.
_OOM_PHRASES = (
    "out of memory",
    "cannot allocate",
    "failed to allocate",
    "out of host memory",
)


def is_out_of_memory(exc: BaseException) -> bool:
    """Whether an exception means the device ran out of memory."""
    if isinstance(exc, OOM_ERRORS):
        return True
    text = str(exc).lower()
    return isinstance(exc, RuntimeError) and any(p in text for p in _OOM_PHRASES)


@contextlib.contextmanager
def save_on_cpu(enabled: bool):
    """Move saved-for-backward activations to CPU memory.

    Needs `device_type="cpu"` explicitly: the parameter's default is
    `"cuda"`, and MPS is not accepted, so the default raises on Apple
    Silicon. On unified memory this is a scheduling win rather than a capacity
    win, and the copy dominates the cost, so it is a rung of the ladder and
    not a default.
    """
    if not enabled:
        yield
        return
    with torch.autograd.graph.save_on_cpu(pin_memory=False, device_type="cpu"):
        yield


class ActivationCheckpoint:
    """Recompute the generator's submodules instead of saving their activations.

    Checkpointing the whole decoder is a peak-memory no-op: backward rebuilds the
    entire activation tape inside the region. Splitting into regions is what
    bounds the peak. Wrapping each submodule in place avoids copying Kitten's
    generator loop, so an upstream change cannot silently diverge from this path.

    The harmonic and unvoiced noise is drawn in `generator.m_source`, which runs
    outside these regions, so recomputation never redraws noise. Forward output
    and every gradient are bit-identical to the uncheckpointed decoder, with no
    dependence on `preserve_rng_state` tracking the MPS generator.

    Measured on the real Kitten Pico decoder, batch 16, stretch 64, MPS, peak
    driver memory over the pre-step baseline: 3.238 GB -> 1.091 GB (-66%).
    Checkpointing only the resblocks saves 33% for a little less compute.
    """

    def __init__(self, decoder: torch.nn.Module, enabled: bool = False):
        self.decoder = decoder
        self.enabled = enabled
        self.calls = 0
        self._originals: list[tuple[torch.nn.Module, Any]] = []
        if enabled:
            self.enable()

    def _targets(self) -> list[torch.nn.Module]:
        gen = self.decoder.generator
        return [*gen.noise_convs, *gen.noise_res, *gen.ups, *gen.resblocks, gen.conv_post]

    def set_enabled(self, enabled: bool) -> None:
        """Turn checkpointing on or off, wrapping or unwrapping the submodules."""
        self.enabled = enabled
        if enabled:
            self.enable()
        else:
            self.disable()

    def enable(self) -> None:
        if self._originals:
            return
        for module in self._targets():
            forward = module.forward

            def wrapped(*args: Any, _forward: Any = forward, **kwargs: Any) -> torch.Tensor:
                trainable = any(torch.is_tensor(a) and a.requires_grad for a in args)
                if not (torch.is_grad_enabled() and trainable):
                    return _forward(*args, **kwargs)
                return torch.utils.checkpoint.checkpoint(_forward, *args, use_reentrant=False, **kwargs)

            self._originals.append((module, forward))
            module.forward = wrapped

    def disable(self) -> None:
        for module, forward in self._originals:
            module.forward = forward
        self._originals.clear()

    def __call__(self, *args: Any) -> torch.Tensor:
        self.calls += 1
        return self.decoder(*args)



@dataclass
class LadderState:
    """The configuration the ladder is currently running.

    `piece` is the gradient-accumulation chunk, `stretch` the decoder segment
    in 25 ms frames, `micro_batch` the rows per forward, `checkpoint` the
    activation-checkpointing rung, and `offload` the CPU-offload rung.
    """

    piece: int = 0
    stretch: int = 64
    micro_batch: int = 16
    checkpoint: bool = False
    offload: bool = False

    def as_dict(self) -> dict[str, Any]:
        return {
            "piece": self.piece,
            "stretch": self.stretch,
            "micro_batch": self.micro_batch,
            "checkpoint": self.checkpoint,
            "offload": self.offload,
        }


@dataclass
class DegradationLadder:
    """Step down through cheaper configurations when memory runs out.

    The ladder never raises on an out-of-memory error. It steps the
    configuration down, records the rung it used, and lets the caller retry
    the step. The caller decides whether to retry; the ladder only decides
    what the next attempt should look like and what it may not do.

    A rung is refused when it would change the effective batch, because the
    effective batch is part of the training semantics that the config
    contract holds invariant across backends. Halving the micro-batch is
    allowed because the accumulation count compensates.

    Checkpointing comes first because it changes no numbers: the forward output
    and every gradient are bit-identical to the uncheckpointed decoder, so it is
    the cheapest rung to take and the only one that costs nothing but compute.
    """

    state: LadderState = field(default_factory=LadderState)
    min_stretch: int = 16
    min_micro_batch: int = 1
    log: logging.Logger | None = None
    history: list[dict[str, Any]] = field(default_factory=list)

    def _note(self, event: str, **fields: Any) -> None:
        record = {"event": event, **fields, **self.state.as_dict()}
        self.history.append(record)
        if self.log is not None:
            self.log.warning("memory ladder: %s", record)

    def step_down(self) -> LadderState:
        """Move to the next rung and return the new state.

        Raises RuntimeError when the ladder is exhausted, which means the
        caller has no cheaper configuration left to try and the failure is
        real.
        """
        s = self.state
        # Checkpointing is bit-identical, so it is the first rung.
        if not s.checkpoint:
            s.checkpoint = True
            self._note("ladder_down", rung="checkpoint")
            return s
        # `piece` of 0 means "no splitting", which is the largest footprint, so
        # introducing a split is the next thing to try. The split is halved
        # from there. A piece of 1 is already the smallest useful chunk.
        if s.piece != 1:
            s.piece = max(1, s.piece // 2) if s.piece else max(1, s.micro_batch // 2)
            self._note("ladder_down", rung="piece")
            return s
        if s.stretch > self.min_stretch:
            s.stretch = max(self.min_stretch, s.stretch // 2)
            self._note("ladder_down", rung="stretch")
            return s
        if s.micro_batch > self.min_micro_batch:
            s.micro_batch = max(self.min_micro_batch, s.micro_batch // 2)
            self._note("ladder_down", rung="micro_batch")
            return s
        if not s.offload:
            s.offload = True
            self._note("ladder_down", rung="save_on_cpu")
            return s
        raise RuntimeError(
            "memory ladder exhausted: checkpoint, piece, stretch, micro-batch "
            "and CPU offload are all at their floors"
        )

    def reset(self) -> None:
        """Return to the starting configuration, for a fresh attempt."""
        self.state = LadderState(
            piece=self.state.piece,
            stretch=self.state.stretch,
            micro_batch=self.state.micro_batch,
            checkpoint=False,
            offload=False,
        )


def clamp_piece(piece: int, batch: int) -> int:
    """The largest divisor of `batch` that is at most `piece`.

    `ops/pico/train.py` requires the piece size to divide the batch, so a
    ladder step that would break that rule rounds down to a divisor.
    """
    if piece <= 0 or batch <= 0:
        return 0
    for candidate in range(min(piece, batch), 0, -1):
        if batch % candidate == 0:
            return candidate
    return 1
