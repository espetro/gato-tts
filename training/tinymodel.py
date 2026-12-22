"""Tiny flow-matching model and synthetic data for the measured pilot.

This is deliberately NOT the Pocket-TTS model. The pilot exists to
measure the training venue (steps/s, VRAM, throughput, checkpoint write
time, kill-and-resume), so the model only needs to exercise the same
plumbing shape: embedding lookup, transformer forward/backward, a
regression loss, and a deterministic sampler with a resumable position.
The real Pocket model arrives with the upstream fork integration
(docs/training-pilot.md, "What is stubbed").

Flow-matching shape, in the spirit of the target architecture: a text
token sequence conditions a transformer that predicts the velocity of a
continuous latent under a noising schedule. Everything is plain
``torch.nn``; no external model code.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class TinyFlowConfig:
    width: int = 128
    layers: int = 2
    heads: int = 4
    seq_len: int = 48
    vocab: int = 64
    latent_dim: int = 16
    dropout: float = 0.0

    def to_dict(self) -> dict:
        return asdict(self)


class TinyFlowModel(nn.Module):
    """Text-conditioned velocity predictor on noised latents."""

    def __init__(self, config: TinyFlowConfig):
        super().__init__()
        self.config = config
        self.token_emb = nn.Embedding(config.vocab, config.width)
        self.time_emb = nn.Linear(1, config.width)
        self.in_proj = nn.Linear(config.latent_dim, config.width)
        layer = nn.TransformerEncoderLayer(
            d_model=config.width,
            nhead=config.heads,
            dim_feedforward=config.width * 4,
            dropout=config.dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.backbone = nn.TransformerEncoder(layer, num_layers=config.layers)
        self.out_proj = nn.Linear(config.width, config.latent_dim)
        self.register_buffer(
            "pos", torch.arange(config.seq_len)[None, :, None], persistent=False
        )

    def forward(
        self, tokens: torch.Tensor, x_t: torch.Tensor, t: torch.Tensor
    ) -> torch.Tensor:
        """tokens: (B, S) long, x_t: (B, S, D) latents, t: (B,) in [0, 1]."""
        condition = self.token_emb(tokens) + self.time_emb(t[:, None, None])
        hidden = self.in_proj(x_t) + condition
        hidden = self.backbone(hidden)
        return self.out_proj(hidden)


def flow_loss(
    model: TinyFlowModel,
    tokens: torch.Tensor,
    latents: torch.Tensor,
    noise: torch.Tensor,
    t: torch.Tensor,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Optimal-transport flow-matching loss: predict x1 - x0 velocity."""
    x_t = (1.0 - t)[:, None, None] * noise + t[:, None, None] * latents
    velocity_target = latents - noise
    predicted = model(tokens, x_t, t)
    return F.mse_loss(predicted, velocity_target)


class SyntheticSampler:
    """Deterministic infinite sampler with an explicit resumable position.

    Stands in for the real dataloader+shard position in checkpoints:
    resuming restores ``index`` and the batch stream continues exactly
    where it stopped. Data is random, not audio; the pilot measures the
    venue, not model quality.
    """

    def __init__(
        self,
        batch_size: int,
        seq_len: int,
        latent_dim: int,
        vocab: int,
        seed: int = 0,
        device: torch.device | str = "cpu",
    ):
        self.batch_size = batch_size
        self.seq_len = seq_len
        self.latent_dim = latent_dim
        self.vocab = vocab
        self.seed = seed
        self.device = device
        self.index = 0
        self._generator = torch.Generator().manual_seed(seed)

    def next_batch(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        g = self._generator
        tokens = torch.randint(0, self.vocab, (self.batch_size, self.seq_len), generator=g)
        latents = torch.randn(self.batch_size, self.seq_len, self.latent_dim, generator=g)
        noise = torch.randn(self.batch_size, self.seq_len, self.latent_dim, generator=g)
        t = torch.rand(self.batch_size, generator=g)
        self.index += 1
        return (
            tokens.to(self.device),
            latents.to(self.device),
            noise.to(self.device),
            t.to(self.device),
        )

    def state_dict(self) -> dict:
        return {"index": self.index, "seed": self.seed, "generator": g_state_bytes(self._generator)}

    def load_state_dict(self, state: dict) -> None:
        self.index = state["index"]
        self.seed = state["seed"]
        restore_generator(self._generator, state["generator"])


def g_state_bytes(generator: torch.Generator) -> bytes:
    return generator.get_state().clone().numpy().tobytes()


def restore_generator(generator: torch.Generator, blob: bytes) -> None:
    import numpy as np

    generator.set_state(torch.from_numpy(np.frombuffer(blob, dtype=np.uint8).copy()))


def tiny_cpu_config() -> TinyFlowConfig:
    """Size used by the Apple Silicon smoke: seconds on CPU, <1 GB RAM."""
    return TinyFlowConfig(width=64, layers=1, heads=4, seq_len=24, latent_dim=8)


def param_sha256(model: nn.Module) -> str:
    """Bitwise fingerprint of all parameters, for resume continuity checks."""
    import hashlib

    digest = hashlib.sha256()
    for tensor in model.state_dict().values():
        digest.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()
