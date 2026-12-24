"""Blocking parity tests: the training fake-quant grid equals the packer grid.

The QAT assessment (docs/research/2026-12-23-qat-first-training-assessment.md
§3) made fake-quant/packer parity a blocking precondition, not a nice-to-have:
QAT learns the noise of ITS quantizer, so a grid that differs from the packer
optimizes the wrong noise and pays both the QAT tax and the PTQ loss.

These tests pin, byte for byte:
1. fake-quant dequantized values equal the packer's dequantized values;
2. pack(fake_quant(w)) == pack(w) — quantizing an already-quantized tensor is
   idempotent (the grid is a fixed point);
3. the byte length equals sizecheck.pack_row_int4_bytes for both even and odd
   column counts;
4. the training-side FakeQuantInt4Row and the packer use the SAME scale clamp
   (the historical 1e-12 vs 1e-8 divergence), including on degenerate rows.
"""

from __future__ import annotations

import torch

from training import quant, sizecheck


def _deq_from_int(q: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    return q.float() * scale


def test_fake_quant_matches_packer_dequant():
    torch.manual_seed(0)
    w = torch.randn(64, 33)  # odd column count exercises the tail nibble
    deq_train = quant.quantize_dequantize(w, bits=4)
    q, scale = quant.quantize_int(w, bits=4)
    deq_pack = _deq_from_int(q, scale)
    assert torch.equal(deq_train, deq_pack)


def test_pack_fake_quant_is_idempotent():
    """pack(fake_quant(w)) == pack(w): the grid is a fixed point."""
    torch.manual_seed(1)
    w = torch.randn(48, 32)
    deq = quant.quantize_dequantize(w, bits=4)
    assert quant.pack_int4(deq) == quant.pack_int4(w)


def test_pack_int4_byte_length_matches_formula_even_and_odd():
    for cols in (32, 33, 512, 513):
        w = torch.randn(16, cols)
        assert len(quant.pack_int4(w)) == sizecheck.pack_row_int4_bytes(16, cols)


def test_int4_codes_stay_in_signed_range():
    w = torch.randn(32, 64) * 3.0
    q, _ = quant.quantize_int(w, bits=4)
    assert int(q.min()) >= -8 and int(q.max()) <= 7


def test_int8_packing_is_one_byte_per_value_plus_scale():
    w = torch.randn(8, 16)
    payload = quant.pack_int8(w)
    assert len(payload) == sizecheck.pack_row_int8_bytes(8, 16)
    assert len(payload) == 8 * 16 + 2 * 8


def test_degenerate_rows_use_shared_scale_clamp():
    """Rows near the scale floor must not diverge between fake-quant and packer.

    This is the exact case where the old 1e-12 (fake-quant) and 1e-8 (packer)
    clamps disagreed. Both now go through quant.quantize_int/quantize_dequantize,
    so the dequantized results are identical even in the degenerate regime.
    """
    w = torch.randn(8, 16) * 1e-11
    w[3] = 0.0  # an all-zero row
    deq_train = quant.quantize_dequantize(w, bits=4)
    q, scale = quant.quantize_int(w, bits=4)
    deq_pack = _deq_from_int(q, scale)
    assert torch.equal(deq_train, deq_pack)
    # The scale floor is the shared constant, so a near-zero row gets the
    # clamped scale rather than a divided-by-tiny value.
    assert torch.isfinite(scale).all()


def test_zero_row_packs_without_nans():
    w = torch.zeros(4, 8)
    payload = quant.pack_int4(w)
    assert len(payload) == sizecheck.pack_row_int4_bytes(4, 8)
    # all nibbles decode to the zero code (8 in the +8 offset domain)
    assert set(payload[: (4 * 8) // 2]) == {0x88}


def test_relative_error_is_small_for_real_scale_weights():
    torch.manual_seed(2)
    w = torch.randn(64, 64)
    err = quant.relative_error(w, bits=4)
    # int4 per-row on unit-gaussian weights is ~10% mean-abs error; anything
    # near 1.0 would mean the quantizer is not actually active.
    assert 0.0 < err < 0.25


def test_int8_relative_error_is_far_smaller_than_int4():
    torch.manual_seed(3)
    w = torch.randn(64, 64)
    assert quant.relative_error(w, bits=8) < quant.relative_error(w, bits=4) / 4


def test_qat_spike_uses_the_canonical_grid():
    """The spike's FakeQuantInt4Row must equal the canonical quantizer output."""
    from training.qat_spike import FakeQuantInt4Row

    torch.manual_seed(4)
    w = torch.randn(16, 40)
    assert torch.equal(FakeQuantInt4Row(bits=4)(w), quant.quantize_dequantize(w, 4))
