"""Training dtype selection by device and compute capability.

The CUDA rule (stack doc, training controls): bf16 on Ampere-class GPUs
(compute capability >= 8.0), fp16 with gradient scaling on older GPUs
(T4-class, cc 7.5). ``torch.cuda.is_bf16_supported()`` is deliberately
NOT used: it answers "can this GPU run bf16" (true on T4), not "is bf16
fast here" (false on T4, roughly 4x slower than fp16 in project
measurements). Compute capability is the deciding input.

The MPS rule (Apple Silicon, unified memory): fp32, no scaler. MPS
autocast supports bf16/fp16 (torch >= 2.3) but neither numerics nor
speed are verified in this stack, and fp32 batch-1 training is measured
working (~2 s/step, M4 MacBook Air, 2026-12-23 spike). Half-precision
on MPS is an opt-in experiment via --dtype, not the default: memory
pressure on unified-memory laptops is the binding constraint, and an
unverified numerics change is the wrong way to buy memory.

Pure functions, no torch import: unit-testable on any machine.
"""

from __future__ import annotations

from dataclasses import dataclass

DEVICE_TYPES = ("cpu", "cuda", "mps")


@dataclass(frozen=True)
class DTypeChoice:
    """Resolved training dtype policy for one device."""

    name: str  # "bf16" | "fp16" | "fp32"
    torch_dtype: str  # attribute name on torch, e.g. "bfloat16"
    use_grad_scaler: bool
    device_type: str  # "cpu" | "cuda" | "mps"
    compute_capability: tuple[int, int] | None  # None = non-CUDA
    reason: str


def select_dtype(
    device_type: str,
    compute_capability: tuple[int, int] | None = None,
) -> DTypeChoice:
    """Pick the training dtype for a device.

    ``device_type`` is one of "cpu", "cuda", "mps". ``compute_capability``
    is a ``(major, minor)`` CUDA capability tuple, required for "cuda"
    and ignored otherwise. Raises ValueError on unknown device types,
    negative capability components, or CUDA without a capability.
    """
    if device_type not in DEVICE_TYPES:
        raise ValueError(f"unknown device type: {device_type!r}")
    if device_type == "cpu":
        return DTypeChoice(
            name="fp32",
            torch_dtype="float32",
            use_grad_scaler=False,
            device_type="cpu",
            compute_capability=None,
            reason="CPU device: no half-precision training, smoke tests only",
        )
    if device_type == "mps":
        return DTypeChoice(
            name="fp32",
            torch_dtype="float32",
            use_grad_scaler=False,
            device_type="mps",
            compute_capability=None,
            reason="MPS (Apple Silicon): fp32 default; bf16/fp16 autocast exists "
            "in torch but is numerically unverified in this stack - opt in "
            "explicitly with --dtype for experiments",
        )
    # cuda
    if compute_capability is None:
        raise ValueError("cuda device type requires a compute capability")
    major, minor = compute_capability
    if major < 0 or minor < 0:
        raise ValueError(f"invalid compute capability: {compute_capability}")
    if (major, minor) >= (8, 0):
        return DTypeChoice(
            name="bf16",
            torch_dtype="bfloat16",
            use_grad_scaler=False,
            device_type="cuda",
            compute_capability=(major, minor),
            reason=f"compute capability {major}.{minor} >= 8.0 (Ampere+): "
            "bf16, no gradient scaler needed",
        )
    if (major, minor) >= (7, 0):
        return DTypeChoice(
            name="fp16",
            torch_dtype="float16",
            use_grad_scaler=True,
            device_type="cuda",
            compute_capability=(major, minor),
            reason=f"compute capability {major}.{minor} < 8.0 (Turing, e.g. T4): "
            "fp16 with GradScaler; bf16 is functional but ~4x slower here",
        )
    return DTypeChoice(
        name="fp16",
        torch_dtype="float16",
        use_grad_scaler=True,
        device_type="cuda",
        compute_capability=(major, minor),
        reason=f"compute capability {major}.{minor} < 7.0: fp16 with GradScaler",
    )


def dtype_override(device_type: str, name: str) -> DTypeChoice:
    """Explicit experimental dtype override (--dtype flag).

    Bypasses the device policy table; the caller owns the numerics risk.
    bf16 never uses a scaler; fp16 scales on cuda and mps (torch.amp.GradScaler
    is device-generic since torch 2.3 — verified end-to-end on MPS in torch
    2.9.1, 2026-12-25). fp32 never scales.
    """
    if device_type not in DEVICE_TYPES:
        raise ValueError(f"unknown device type: {device_type!r}")
    table = {
        "fp32": ("float32", False),
        "fp16": ("float16", device_type in ("cuda", "mps")),
        "bf16": ("bfloat16", False),
    }
    if name not in table:
        raise ValueError(f"unknown dtype override: {name!r} (choose from {sorted(table)})")
    torch_dtype, scaler = table[name]
    return DTypeChoice(
        name=name,
        torch_dtype=torch_dtype,
        use_grad_scaler=scaler,
        device_type=device_type,
        compute_capability=None,
        reason=f"explicit --dtype {name} override on {device_type}: "
        "experimental, numerics not policy-verified",
    )
