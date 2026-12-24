"""Canonical deployment-matched quantization for the int4 packed format.

Single source of truth for the symmetric per-output-row int4 (and int8)
weight grid that `training/sizecheck.py` accounts bytes for, that
`training/qat_spike.py` fake-quantizes against, and that the PTQ rehearsal
(`training/ptq_probe.py`) packs for the int4 tax measurement.

Before this module, three near-identical formulas existed in the repo and
they diverged on the scale clamp (1e-12 in the fake-quant, 1e-8 in the
reference packer inside the size test). That divergence is exactly the
"QAT optimizes the wrong noise" failure the QAT assessment made blocking
(docs/research/2026-12-23-qat-first-training-assessment.md §3). One canonical
implementation, shared by training and packing, removes it by construction.

The grid:
- symmetric per-output-row int4, values in [-8, 7], two per byte;
- one fp16 scale per output row, derived from the row max-abs;
- int8 for named "sensitive" groups (the text embedding), one fp16 scale
  per row, one byte per value;
- everything else (biases, norms, small vectors) stays fp32.

Byte contract (must match sizecheck.pack_row_int4_bytes):
    packed = ceil(rows*cols / 2) + 2*rows
The odd-column tail nibble is zero-padded, high nibble first.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

# Deployment scale floor. Chosen to match the reference packer that the size
# test asserts against (the 1e-8 clamp there), so fake-quant and packing agree.
# Real checkpoint rows never approach it (min row abs-max across flow_net is
# ~4.5e-3), so the floor is a degenerate-row guard, not an active lever.
SCALE_EPS = 1e-8


def pack_row_int4_bytes(rows: int, cols: int) -> int:
    """Byte size of a packed int4 row block: nibbles + one fp16 scale per row.

    Each row is padded to a byte boundary independently (the odd tail nibble
    of a row is zero-filled), so the nibble bytes are rows*ceil(cols/2), NOT
    ceil(rows*cols/2). The latter under-counts whenever cols is odd, which is
    exactly the bug the byte-for-byte parity test caught.

    Note the affected quantity is the COLUMN count, not the row count. The
    two real fork tensors with an odd dimension (`flow_lm.conditioner.embed.weight`
    at 4001x1024 and `flow_lm.out_eos.weight` at 1x1024) have odd ROW counts
    and even COLUMN counts, so neither was actually miscounted by the old
    formula. The bug is real; those two tensors are not its victims.
    """
    return rows * ((cols + 1) // 2) + 2 * rows


def pack_row_int8_bytes(rows: int, cols: int) -> int:
    """Byte size of a packed int8 row block: one byte per value + fp16 scale."""
    return rows * cols + 2 * rows


def qmax(bits: int) -> int:
    """Largest representable signed magnitude: 7 for int4, 127 for int8."""
    return 2 ** (bits - 1) - 1


def quantize_dequantize(weight: torch.Tensor, bits: int = 4) -> torch.Tensor:
    """Straight-through fake-quant on a 2-D weight, per-output-row symmetric.

    Forward returns the dequantized grid values; backward is identity (full
    STE). This is the exact grid the packer quantizes to, so training through
    this function optimizes the deployment noise, not an approximation of it.
    """
    if weight.ndim != 2:
        raise ValueError(f"expected 2-D weight, got {tuple(weight.shape)}")
    qm = qmax(bits)
    absmax = weight.abs().amax(dim=1, keepdim=True).clamp_min(SCALE_EPS)
    scale = absmax / qm
    q = torch.round(weight / scale).clamp(-qm - 1, qm)
    deq = q * scale
    return weight + (deq - weight).detach()


def quantize_int(weight: torch.Tensor, bits: int = 4) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize to integer codes + fp16 scale, the packer's exact values.

    Returns (int_codes, scale) where int_codes is in [-qmax-1, qmax] and scale
    is fp32 (cast to fp16 by the packer). The caller packs the codes.
    """
    if weight.ndim != 2:
        raise ValueError(f"expected 2-D weight, got {tuple(weight.shape)}")
    qm = qmax(bits)
    w = weight.detach().float()
    absmax = w.abs().amax(dim=1, keepdim=True).clamp_min(SCALE_EPS)
    scale = absmax / qm
    q = torch.round(w / scale).clamp(-qm - 1, qm)
    # int8 codes stay int8 (the range [-128, 127] fits exactly); int4 codes
    # stay int8 too, since the range [-8, 7] fits.
    return q.to(torch.int8), scale


def relative_error(weight: torch.Tensor, bits: int = 4) -> float:
    """Mean |w - deq| / mean |w|, a deployment-noise diagnostic."""
    with torch.no_grad():
        deq = quantize_dequantize(weight, bits=bits)
        denom = weight.abs().mean().clamp_min(1e-12)
        return float((weight - deq).abs().mean() / denom)


def pack_int4(weight: torch.Tensor) -> bytes:
    """Nibble-pack a 2-D int4 weight + fp16 per-row scale.

    High nibble first, odd column tail zero-padded. Returns raw bytes whose
    length equals `pack_row_int4_bytes(*weight.shape)`.
    """
    q, scale = quantize_int(weight, bits=4)
    nibbles = (q.to(torch.int8) + 8).to(torch.uint8)
    high, low = nibbles[:, 0::2], nibbles[:, 1::2]
    if high.shape[1] != low.shape[1]:  # odd column count
        low = torch.cat([low, torch.zeros_like(high[:, :1])], dim=1)
    values = ((high << 4) | low).to(torch.uint8).numpy().tobytes()
    return values + scale.half().numpy().tobytes()


def pack_int8(weight: torch.Tensor) -> bytes:
    """Pack a 2-D int8 weight + fp16 per-row scale (sensitive groups)."""
    q, scale = quantize_int(weight, bits=8)
    return q.to(torch.int8).numpy().tobytes() + scale.half().numpy().tobytes()


@dataclass
class PackedRow:
    """One quantized 2-D tensor's packed representation, for parity checks."""
    name: str
    rows: int
    cols: int
    bits: int
    payload: bytes

    @property
    def nbytes(self) -> int:
        return len(self.payload)


def pack_tensor(name: str, weight: torch.Tensor, bits: int = 4) -> PackedRow:
    rows, cols = weight.shape
    payload = pack_int4(weight) if bits == 4 else pack_int8(weight)
    return PackedRow(name=name, rows=rows, cols=cols, bits=bits, payload=payload)
