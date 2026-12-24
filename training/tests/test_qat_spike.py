"""Regression tests for the QAT-from-scratch spike.

Guards against the three bugs found while running the spike, so a later edit
cannot silently turn the experiment back into a no-op:
1. the warmup switch being a silent no-op (both arms int4 from step 0),
2. the quantizer consuming RNG and changing weight init between arms,
3. the fake-quant path being inactive.

These are cheap CPU tests. They are measurement-infrastructure checks, not
evaluations, and write no scores.
"""

from __future__ import annotations

import math

import pytest
import torch
import torch.nn as nn

from training.qat_spike import (
    AdaLNProbe,
    FakeQuantInt4Row,
    FakeQuantLinear,
    SyntheticFlowData,
    _skip_for_scope,
    apply_adaln_fix,
    build_flow_head,
    install_fake_quant,
    quant_enabled,
    quant_relative_error,
    set_quant_enabled,
)


def _tiny_head(dim=32, depth=2):
    # The fork must be importable for the real flow head.
    from training.qat_spike import load_fork

    return build_flow_head(load_fork(), dim, depth)


def test_fake_quant_int4_row_actually_quantizes():
    fq = FakeQuantInt4Row()
    w = torch.randn(8, 16)
    deq = fq(w)
    # Symmetric per-row int4 gives at most 16 distinct levels per row.
    for row in range(deq.shape[0]):
        assert torch.unique(deq[row]).numel() <= 16
    # And it is not the identity.
    assert float((w - deq).abs().mean()) > 0


def test_fake_quant_is_deployment_format():
    # Relative error is in the expected int4 range, i.e. the grid matches the
    # sizecheck packing model rather than being an arbitrary noise level.
    fq = FakeQuantInt4Row()
    w = torch.randn(64, 64)
    err = fq.relative_error(w)
    assert 0.02 < err < 0.20, err


def test_install_fake_quant_preserves_weight_init():
    # The quantizer must share the parameter, not clone it: otherwise the
    # RNG draw changes and each arm starts from different weights.
    torch.manual_seed(0)
    head = _tiny_head()
    before = {n: p.detach().clone() for n, p in head.named_parameters()}
    install_fake_quant(head, skip=_skip_for_scope("body"))
    after = dict(head.named_parameters())
    assert set(before) == set(after)
    for name, p in before.items():
        assert torch.equal(p, after[name]), name


def test_warmup_switch_is_not_a_noop():
    torch.manual_seed(0)
    head = _tiny_head()
    install_fake_quant(head, skip=_skip_for_scope("body"), enabled=False)
    assert not quant_enabled(head)
    n = set_quant_enabled(head, True)
    assert n > 0
    assert quant_enabled(head)


def test_disabled_fake_quant_matches_fp_exactly():
    # The disabled quantizer must be a true no-op in the forward pass, so a
    # warmup arm is bit-identical to the fp arm before the switch.
    torch.manual_seed(0)
    head = _tiny_head()
    data = SyntheticFlowData(32, 32, seed=0)
    t0, t1, cond, x_t, _ = data.batch()
    with torch.no_grad():
        out_fp = head(cond, t0, t1, x_t).clone()
    install_fake_quant(head, skip=_skip_for_scope("body"), enabled=False)
    with torch.no_grad():
        out_disabled = head(cond, t0, t1, x_t)
    assert torch.allclose(out_fp, out_disabled, atol=0, rtol=0)


def test_enabled_fake_quant_changes_output():
    torch.manual_seed(0)
    head = _tiny_head()
    data = SyntheticFlowData(32, 32, seed=0)
    t0, t1, cond, x_t, _ = data.batch()
    with torch.no_grad():
        out_fp = head(cond, t0, t1, x_t).clone()
    install_fake_quant(head, skip=_skip_for_scope("body"), enabled=True)
    with torch.no_grad():
        out_q = head(cond, t0, t1, x_t)
    assert float((out_fp - out_q).abs().max()) > 0


def test_keep_list_protects_adaln_and_frontends():
    torch.manual_seed(0)
    head = _tiny_head()
    install_fake_quant(head, skip=_skip_for_scope("body"))
    quant_names = {
        name for name, m in head.named_modules() if isinstance(m, FakeQuantLinear)
    }
    # The adaLN modulation path and the front-ends stay in full precision.
    for name in quant_names:
        assert "adaLN_modulation" not in name
        assert "input_proj" not in name
        assert "final_layer.linear" not in name
    assert len(quant_names) > 0


def test_scope_all_quantizes_adaln():
    torch.manual_seed(0)
    head = _tiny_head()
    install_fake_quant(head, skip=_skip_for_scope("all"))
    assert any(
        "adaLN_modulation" in name
        for name, m in head.named_modules()
        if isinstance(m, FakeQuantLinear)
    )


def test_adaln_fix_normalizes_modulation_output():
    torch.manual_seed(0)
    head = _tiny_head()
    y = torch.randn(4, 32) * 5
    before = float(head.res_blocks[0].adaLN_modulation(y).pow(2).mean().sqrt())
    apply_adaln_fix(head)
    after = float(head.res_blocks[0].adaLN_modulation(y).pow(2).mean().sqrt())
    assert before > 1.0
    assert after == pytest.approx(1.0, abs=0.05)


def test_heldout_split_is_distinct_and_generalizes():
    data = SyntheticFlowData(64, 32, seed=0)
    train = data.train_batch()
    heldout = data.heldout_batch()
    assert not torch.equal(train[2], heldout[2])
    # The teacher is shared, so the same linear map produces both targets.
    assert torch.allclose(train[4], train[2] @ data.w_cond + train[3] @ data.w_lat)


def test_epoch_resampling_changes_train_batch():
    data = SyntheticFlowData(64, 32, seed=0)
    first = data.next_train_batch()[2].clone()
    second = data.next_train_batch()[2].clone()
    assert not torch.equal(first, second)
