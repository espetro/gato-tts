"""Pin the PTQ probe's keep-list: which real tensors each scope quantizes.

The keep-list IS the experiment. If the scope-to-tensor map silently drifts,
the measured tax is attributed to the wrong modules and the gate's verdict is
about a configuration nobody intended to test. These tests assert the map
against the real checkpoint's tensor names.
"""

from __future__ import annotations

import pytest

from training.ptq_probe import SCOPES, quantize_target

# The real checkpoint's flow head names (SimpleMLPAdaLN).
INPUT_PROJ = "flow_lm.flow_net.input_proj.weight"
COND_EMBED = "flow_lm.flow_net.cond_embed.weight"
MLP = "flow_lm.flow_net.res_blocks.0.mlp.0.weight"
ADALN = "flow_lm.flow_net.res_blocks.0.adaLN_modulation.1.weight"
FINAL_LINEAR = "flow_lm.flow_net.final_layer.linear.weight"
FINAL_ADALN = "flow_lm.flow_net.final_layer.adaLN_modulation.1.weight"
TRANSFORMER = "flow_lm.transformer.layers.0.linear1.weight"
TEXT_EMBED = "flow_lm.conditioner.embed.weight"
OUT_EOS = "flow_lm.out_eos.weight"


def test_flow_net_body_protects_the_spikes_keep_list():
    """The QAT spike's winning keep-list, over the real tensor names."""
    assert not quantize_target(INPUT_PROJ, (512, 32), "flow-net-body")
    assert not quantize_target(FINAL_LINEAR, (32, 512), "flow-net-body")
    assert not quantize_target(ADALN, (1536, 512), "flow-net-body")
    assert not quantize_target(FINAL_ADALN, (1024, 512), "flow-net-body")
    # MLP bodies and the conditioning projection are quantized.
    assert quantize_target(MLP, (512, 512), "flow-net-body")
    assert quantize_target(COND_EMBED, (512, 1024), "flow-net-body")


def test_flow_net_body_does_not_touch_the_backbone():
    assert not quantize_target(TRANSFORMER, (4096, 1024), "flow-net-body")


def test_flow_net_all_quantizes_the_adaln_path():
    """The scope the spike showed costs ~58% more held-out loss."""
    assert quantize_target(ADALN, (1536, 512), "flow-net-all")
    assert quantize_target(INPUT_PROJ, (512, 32), "flow-net-all")
    assert quantize_target(FINAL_LINEAR, (32, 512), "flow-net-all")


def test_transformer_body_is_backbone_only():
    assert quantize_target(TRANSFORMER, (4096, 1024), "transformer-body")
    assert not quantize_target(MLP, (512, 512), "transformer-body")


def test_both_combines_backbone_and_protected_flow_head():
    assert quantize_target(TRANSFORMER, (4096, 1024), "both")
    assert quantize_target(MLP, (512, 512), "both")
    assert not quantize_target(INPUT_PROJ, (512, 32), "both")
    assert not quantize_target(ADALN, (1536, 512), "both")


def test_embeddings_stay_fp32_in_every_scope():
    for scope in SCOPES:
        assert not quantize_target(TEXT_EMBED, (4001, 1024), scope)
        assert not quantize_target(OUT_EOS, (1, 1024), scope)


def test_non_2d_tensors_are_never_quantized():
    for scope in SCOPES:
        assert not quantize_target("flow_lm.out_norm.weight", (1024,), scope)
        assert not quantize_target(MLP, (512,), scope)


def test_unknown_scope_raises():
    with pytest.raises(ValueError, match="unknown scope"):
        quantize_target(MLP, (512, 512), "nonsense")


def test_every_documented_scope_is_valid():
    assert set(SCOPES) == {
        "transformer-body",
        "flow-net-body",
        "flow-net-all",
        "both",
        "all-linear",
    }
