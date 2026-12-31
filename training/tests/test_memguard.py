"""The memory guard must actually degrade, and must not change semantics.

These tests pin the ladder's order and its floor, the checkpoint wrapper's
behaviour, and the OOM detection. The ladder's order is a design contract:
cheaper levers come first, offload is last.
"""
import os
import sys
from pathlib import Path

import pytest
import torch

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "ops/pico"))
import memguard  # noqa: E402


# --- OOM detection ---


def test_torch_out_of_memory_is_detected():
    assert memguard.is_out_of_memory(torch.OutOfMemoryError("out of memory"))


def test_mps_style_runtime_error_is_detected():
    assert memguard.is_out_of_memory(RuntimeError("MPS backend out of memory"))


def test_unrelated_runtime_error_is_not_detected():
    assert not memguard.is_out_of_memory(RuntimeError("Placeholder storage has not been allocated"))


def test_value_error_is_not_detected():
    assert not memguard.is_out_of_memory(ValueError("out of memory"))


# --- the ladder ---


def test_ladder_starts_with_checkpoint():
    lad = memguard.DegradationLadder(state=memguard.LadderState(piece=8, stretch=64, micro_batch=16))
    lad.step_down()
    assert lad.state.checkpoint, "checkpointing is bit-identical, so it comes first"
    assert lad.state.piece == 8, "piece must not change before checkpointing"
    assert lad.state.stretch == 64
    assert not lad.state.offload


def test_ladder_order_is_checkpoint_then_piece_then_stretch_then_batch_then_offload():
    lad = memguard.DegradationLadder(state=memguard.LadderState(piece=4, stretch=32, micro_batch=4))
    lad.step_down()
    assert lad.state.checkpoint, "checkpointing is the first rung"
    lad.step_down()
    assert lad.state.piece == 2
    lad.step_down()
    assert lad.state.piece == 1
    lad.step_down()
    assert lad.state.stretch == 16, "stretch comes after piece"
    lad.step_down()
    assert lad.state.micro_batch == 2, "micro-batch comes after stretch"
    lad.step_down()
    assert lad.state.micro_batch == 1
    lad.step_down()
    assert lad.state.offload, "offload is the last rung"


def test_ladder_exhaustion_raises():
    lad = memguard.DegradationLadder(state=memguard.LadderState(piece=1, stretch=16, micro_batch=1,
                                                                checkpoint=True, offload=True))
    with pytest.raises(RuntimeError, match="exhausted"):
        lad.step_down()


def test_ladder_stretch_respects_its_floor():
    lad = memguard.DegradationLadder(state=memguard.LadderState(piece=1, stretch=32, micro_batch=1,
                                                                checkpoint=True),
                                     min_stretch=16)
    lad.step_down()
    assert lad.state.stretch == 16
    lad.step_down()
    assert lad.state.stretch == 16, "stretch must not go below its floor"


def test_ladder_records_every_rung():
    lad = memguard.DegradationLadder(state=memguard.LadderState(piece=4, stretch=64, micro_batch=16))
    lad.step_down()
    lad.step_down()
    assert len(lad.history) == 2
    assert all(r["event"] == "ladder_down" for r in lad.history)
    assert lad.history[0]["rung"] == "checkpoint"
    assert lad.history[1]["rung"] == "piece"


def test_clamp_piece_keeps_divisibility():
    assert memguard.clamp_piece(3, 16) == 2, "3 does not divide 16, so round down"
    assert memguard.clamp_piece(4, 16) == 4
    assert memguard.clamp_piece(0, 16) == 0
    assert memguard.clamp_piece(8, 16) == 8


# --- the checkpoint wrapper ---


def test_checkpoint_disabled_is_a_plain_forward():
    dec = torch.nn.Identity()
    ck = memguard.ActivationCheckpoint(dec, enabled=False)
    x = torch.randn(2, 3)
    assert ck(x) is x
    assert ck.calls == 1


def _toy_decoder(stochastic=False):
    """Minimal decoder-shaped object with the generator attributes we wrap."""

    class Generator(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.ups = torch.nn.ModuleList([torch.nn.ConvTranspose1d(4, 4, 4, 2, 1)])
            self.resblocks = torch.nn.ModuleList([torch.nn.Sequential(torch.nn.Conv1d(4, 4, 1), torch.nn.ReLU())])
            self.noise_convs = torch.nn.ModuleList([torch.nn.Conv1d(4, 4, 1)])
            self.noise_res = torch.nn.ModuleList([torch.nn.Conv1d(4, 4, 1)])
            self.conv_post = torch.nn.Conv1d(4, 4, 1)
            self.stochastic = stochastic

        def forward(self, x, s, f0):
            if self.stochastic:
                x = x + torch.randn_like(x)
            x = self.ups[0](x)
            for m in (self.resblocks[0], self.noise_convs[0], self.noise_res[0], self.conv_post):
                x = m(x)
            return x

    class Decoder(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.generator = Generator()

        def forward(self, x, s, f0):
            return self.generator(x, s, f0)

    return Decoder()


def test_checkpoint_enabled_recomputes_and_restores_modules():
    dec = _toy_decoder()
    ck = memguard.ActivationCheckpoint(dec, enabled=True)
    x = torch.randn(2, 4, 8, requires_grad=True)
    s = f0 = torch.randn(2, 4)
    out = ck(x, s, f0)
    out.sum().backward()
    assert ck.calls == 1
    assert x.grad is not None
    assert ck._originals, "enabled must wrap the submodules"
    ck.set_enabled(False)
    assert not ck._originals, "disabling must restore the originals"
    ck.set_enabled(True)
    assert ck._originals, "re-enabling must wrap again"


def test_checkpoint_matches_plain_forward_and_gradients_exactly():
    dec = _toy_decoder()
    plain = memguard.ActivationCheckpoint(dec, enabled=False)
    ck = memguard.ActivationCheckpoint(dec, enabled=True)
    x = torch.randn(2, 4, 8, requires_grad=True)
    s = f0 = torch.randn(2, 4)

    torch.manual_seed(0)
    a = plain(x, s, f0)
    a.sum().backward()
    ga = x.grad.clone()
    x.grad = None
    torch.manual_seed(0)
    b = ck(x, s, f0)
    b.sum().backward()
    assert torch.equal(a, b), "checkpointed forward must be bit-identical"
    assert torch.equal(ga, x.grad), "checkpointed gradients must be bit-identical"


def test_checkpoint_inference_skips_recompute_context():
    dec = _toy_decoder()
    ck = memguard.ActivationCheckpoint(dec, enabled=True)
    x = torch.randn(2, 4, 8)
    s = f0 = torch.randn(2, 4)
    with torch.no_grad():
        out = ck(x, s, f0)
    assert out.shape == (2, 4, 16)


def test_checkpoint_does_not_redraw_noise():
    """The generator draws its noise outside the checkpointed regions.

    If a checkpointed region redrew noise on recomputation, the gradients would
    differ from the uncheckpointed run, which is exactly the defect that the
    whole-decoder implementation had.
    """
    dec = _toy_decoder(stochastic=True)
    plain = memguard.ActivationCheckpoint(dec, enabled=False)
    ck = memguard.ActivationCheckpoint(dec, enabled=True)
    x = torch.randn(2, 4, 8, requires_grad=True)
    s = f0 = torch.randn(2, 4)
    torch.manual_seed(0)
    a = plain(x, s, f0)
    a.sum().backward()
    ga = x.grad.clone()
    x.grad = None
    torch.manual_seed(0)
    b = ck(x, s, f0)
    b.sum().backward()
    assert torch.equal(a, b)
    assert torch.equal(ga, x.grad)


def test_checkpoint_enable_disable_roundtrip():
    dec = _toy_decoder()
    ck = memguard.ActivationCheckpoint(dec, enabled=True)
    ck.enable()
    assert ck._originals, "enable() must wrap submodules"
    ck.disable()
    assert not ck._originals, "disable() must restore originals"


def test_checkpoint_is_wired_into_the_trainer():
    src = (REPO / "ops/pico/train.py").read_text()
    assert "memguard.ActivationCheckpoint" in src
    assert "memguard.save_on_cpu" in src
    assert "--memory-ladder" in src
    assert "is_out_of_memory" in src


# --- the trainer's recovery path ---


def test_critics_are_re_enabled_after_a_failed_step():
    """An OOM between freezing the critics and restoring them must not kill the retry.

    `piece_step` freezes the critics while they judge the generated audio. If the
    step dies inside that window the restore was skipped, and the retry raised
    "element 0 of tensors does not require grad".
    """
    src = (REPO / "ops/pico/train.py").read_text()
    piece = src[src.index("def piece_step"):src.index("def batch")]
    assert "finally:" in piece, "the critics must be restored even when the step fails"
    assert "requires_grad_(True)" in piece


def test_a_single_row_piece_still_gives_the_critics_a_row():
    """The critics judge every other row, so a piece of one row on an odd step
    would hand them an empty batch."""
    src = (REPO / "ops/pico/train.py").read_text()
    assert "if m == 1 else slice(self.step % 2, None, 2)" in src


def test_oom_retry_clears_partial_gradients():
    """An OOM part-way through a piece loop leaves partial accumulation behind."""
    src = (REPO / "ops/pico/train.py").read_text()
    oom = src[src.index("memory_oom"):src.index("memory_ladder\", step")]
    assert "zero_grad" in oom, "a retry must not double-count the pieces that succeeded"


def test_save_on_cpu_context_is_optional():
    x = torch.randn(4, 4, requires_grad=True)
    with memguard.save_on_cpu(False):
        y = x * 2
    assert y.requires_grad
    with memguard.save_on_cpu(True):
        y = x * 2
        y.sum().backward()
    assert x.grad is not None
