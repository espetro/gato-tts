"""Training dtype selection by device and compute capability.

The CUDA rule (stack doc, training controls): bf16 on Ampere-class GPUs
(compute capability >= 8.0), fp16 with gradient scaling on older GPUs
(T4-class, cc 7.5). ``torch.cuda.is_bf16_supported()`` is deliberately
NOT used: it answers "can this GPU run bf16" (true on T4), not "is bf16
fast here" (false on T4, roughly 4x slower than fp16 in project
measurements). Compute capability is the deciding input.

The MPS rule (Apple Silicon, unified memory): fp32, no scaler. This note
used to say that MPS half-precision numerics and speed were unverified and
that fp32 was the default. That was measured on 2026-12-28 and the
measurement REVERSED the claim: a probe on Linear(1024,1024) showed bf16
0.437 ms against 1.37 ms for fp32, and a dense matmul 0.042 ms against
0.112 ms, so bf16 looked like the faster default. That probe did not
transfer to our model. On the real Kitten Pico decoder, forward and
backward at batch 16 and stretch 64, fp32 took 1188.3 ms and bf16 took
1408.0 ms, so bf16 is 0.84x, i.e. SLOWER. The reason is architectural:
MPS has no native bf16 convolution kernel at useful widths, and this
model is convolution-dominated rather than matmul-dominated. Per op, bf16
was 0.40x to 0.93x on conv1d, 0.62x to 0.84x on conv2d at small widths,
0.76x to 0.87x on matmul, and only 1.60x on the widest ConvTranspose1d,
2.23x on the widest conv2d and 1.62x on iSTFT. A blanket autocast is a
net loss.

So MPS stays fp32 by default, and fp32 stays available everywhere. The
fp16 override is still supported for experiments, with a scaler.

Two further MPS boundaries, both measured on the real model. torch.nn.LSTM
has no MPS kernel and raises "Placeholder storage has not been allocated on
MPS device!"; with PYTORCH_ENABLE_MPS_FALLBACK=1 it runs on the CPU
instead, and under bf16 autocast it raises "input must have the type
torch.float32, got type torch.bfloat16", because the CPU kernel is
fp32-only. No MPS training path may put an LSTM under autocast. And the
LSTM is faster on the MPS kernel than on the CPU at the predictor's long
sequence: at sequence 2048, 40.45 ms on MPS against 151.73 ms on the CPU.

Evidence: docs/research/2026-12-28-device-speed-and-memory-plan.md.

What the same audit settled, so it is not re-litigated: base torch on MPS
has no int8 compute. aten::_int_mm raises NotImplementedError for the MPS
device, and quantized tensors cannot be moved to MPS at all. torchao's MPS
paths work but dequantize and run a dense float matmul, measuring 11x
slower than dense bf16 for int8 weights and 113x slower for int8
activations. int8 and int4 remain EXPORT formats, where they are proven
near-lossless, and are not training targets.
Evidence: docs/research/2026-12-28-quantization-mps-audit.md.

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
            reason="MPS (Apple Silicon): fp32 default, measured. bf16 is 0.84x "
            "on the real Pico decoder (1188.3 ms against 1408.0 ms) because "
            "MPS has no native bf16 convolution kernel at useful widths and "
            "this model is convolution-dominated. Opt in with --dtype for "
            "experiments; do not put an LSTM under autocast, it has no MPS "
            "kernel",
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
