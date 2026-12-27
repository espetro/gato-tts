"""The MLX step has to be the PyTorch step: same batches, no dropout, and the weights must stay the same."""
import sys
from pathlib import Path

import pytest
import torch

pytest.importorskip("mlx.core")
sys.path.insert(0, str(Path(__file__).parents[1]))
import tag  # noqa: E402
from tag_mlx import Trainer  # noqa: E402


@pytest.mark.parametrize("format,close", [("fp32", 2e-4), ("fp16", 5e-3), ("bf16", 2e-2)])
def test_same_steps(format, close):
    torch.manual_seed(1)
    net = tag.Tagger(20, 12, 16, 24, 2, 0.0)
    mlx = Trainer(net, 2, 0.0, format)
    optimizer = torch.optim.AdamW(net.parameters(), lr=3e-3, weight_decay=0.01)
    plan = torch.optim.lr_scheduler.OneCycleLR(optimizer, 3e-3, total_steps=20, pct_start=0.1)
    loss_of = torch.nn.CrossEntropyLoss(ignore_index=-100, label_smoothing=0.05)
    for i in range(12):
        x, y = torch.randint(0, 21, (13 + i % 3, 5 + i % 4)), torch.randint(0, 12, (13 + i % 3, 5 + i % 4))
        y[0, 2:] = -100
        there = mlx.step(x, y, plan.get_last_lr()[0], optimizer.param_groups[0]["betas"][0])
        loss = loss_of(net(x).flatten(0, 1), y.flatten())
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        optimizer.step()
        plan.step()
        assert there == pytest.approx(loss.item(), abs=close)
    other = tag.Tagger(20, 12, 16, 24, 2, 0.0)
    mlx.give(other)
    for (name, a), b in zip(net.state_dict().items(), other.state_dict().values()):
        assert (a - b).abs().max() < 10 * close, name
