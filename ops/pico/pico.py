"""Batched, trainable access to the Kitten TTS 2 Pico networks (Apache-2.0 source and weights)."""
import importlib
import json
import os
import sys
import types
from pathlib import Path

import numpy as np
import packfmt
import torch
import torchaudio

KITTEN = Path(os.environ.get("KITTEN_DIR", "/Volumes/KeVagiBe/agents/cache/tiny-tts/kitten"))
VOCAB = json.loads((KITTEN / "pico/vocab.json").read_text())
SR, HOP, FRAME = 24000, 300, 600  # audio, pitch/loudness step, duration step


def _networks():
    """Import only the network files, not the package with its GPL phonemizer imports."""
    base = KITTEN / "src-tts/kittenml/kittentts2_tiny"
    for name, path in (("kpkg", base), ("kpkg.networks", base / "networks")):
        if name not in sys.modules:
            m = types.ModuleType(name)
            m.__path__ = [str(path)]
            sys.modules[name] = m
    return importlib.import_module("kpkg.networks.modules")


def load(weights=None, lang="es", device="cpu"):
    from safetensors.torch import load_file
    cfg = json.loads((KITTEN / "pico/config.json").read_text())["models"][f"kitten_tts_2_pico_{lang}"]["architecture"]
    net = torch.nn.ModuleDict(_networks().build_modules(cfg))
    net.load_state_dict(load_file(str(weights or KITTEN / f"pico/kitten_tts_2_pico_{lang}.safetensors")))
    return net.to(device).eval()


def voices(lang="es"):
    z = np.load(KITTEN / f"pico/voices_{lang}.npz")
    return {k: z[k].astype("float32") for k in z.files}


def mask(lens, n):
    return torch.arange(n, device=lens.device)[None] >= lens[:, None]


def encode(net, tok, lens, style):
    """tok [B, T] -> text features [B, C, T], prosody features [B, T, C], durations in frames [B, T]."""
    m, sp = mask(lens, tok.shape[1]), style[:, 128:]
    te = net.text_encoder(tok, lens, m)
    h = net.bert_encoder(net.bert(tok, attention_mask=(~m).int())).transpose(-1, -2)
    d = net.predictor.text_encoder(h, sp, lens, m)
    x, _ = net.predictor.lstm(d)
    bins = net.predictor.duration_proj(x)
    return te, d, torch.sigmoid(bins).sum(-1).masked_fill(m, 0), bins


def expand(dur):
    """Durations [B, T] -> alignment [B, T, F]."""
    end = dur.cumsum(1)
    f = torch.arange(int(end[:, -1].max()), device=dur.device)[None, None]
    return ((f < end[..., None]) & (f >= (end - dur)[..., None])).float()


@torch.no_grad()
def synth(net, tok, style, speed=1.0, noise_seed=None):
    if noise_seed is not None:
        torch.manual_seed(noise_seed)
    dev = next(net.parameters()).device
    tok = torch.tensor([tok], device=dev)
    style = torch.as_tensor(style, device=dev).reshape(1, -1)
    te, d, soft, _ = encode(net, tok, torch.tensor([tok.shape[1]], device=dev), style)
    dur = (soft / speed).round().clamp(min=1).long()
    a = expand(dur)
    f0, n = net.predictor.F0Ntrain(d.transpose(-1, -2) @ a, style[:, 128:])
    w = net.decoder(te @ a, f0, n, style[:, :128]).reshape(-1)
    return w.float().cpu().numpy(), dur[0].cpu().numpy(), f0[0].float().cpu().numpy(), n[0].float().cpu().numpy()


class Mel(torch.nn.Module):
    """StyleTTS2 log-mel; `loudness` is the per-frame value the prosody predictor outputs."""

    def __init__(self):
        super().__init__()
        self.m = torchaudio.transforms.MelSpectrogram(SR, 2048, 1200, HOP, n_mels=80)

    def forward(self, wav):
        n = wav.shape[-1] // HOP
        return (torch.log(1e-5 + self.m(wav)) + 4)[..., :n] / 4

    @staticmethod
    def loudness(mel):
        return torch.log(torch.exp(mel * 4 - 4).norm(dim=-2))


class Rows:
    """A prepared set on disk, read through memory maps.

    A format v1 pack carries audio, pitch and the rows. A format v2 pack adds
    four per-frame tracks in their own files, plus the pause boundaries. Both
    load here: the extra files are memory mapped when they exist and
    `features()` returns empty tracks for a row that does not have them, so
    every current pack keeps working and no caller has to ask which format it
    has.
    """

    def __init__(self, path, split=None):
        self.path = Path(path)
        self.rows = [json.loads(x) for x in (self.path / "rows.jsonl").open()]
        if split:
            self.rows = [r for r in self.rows if r["split"] == split]
        self.a = np.memmap(self.path / "audio.i16", "<i2", "r")
        self.f = np.memmap(self.path / "f0.f16", "<f2", "r")
        self.extra = {}
        for name in packfmt.TRACK_FILES:
            p = self.path / name
            if p.exists():
                self.extra[name] = np.memmap(p, "<f2", "r")
        # The pause boundaries, keyed by the offsets of the row they belong to.
        self.pauses = packfmt.read_pauses(self.path)

    def __len__(self):
        return len(self.rows)

    def wav(self, r):
        return self.a[r["off"]: r["off"] + r["n"]].astype("float32") / 32767

    def f0(self, r):
        return self.f[r["f0"]: r["f0"] + r["nf"]].astype("float32")

    def features(self, r):
        """The extra per-frame tracks and pause boundaries for a row.

        A track the row does not have comes back empty rather than raising,
        because a v1 pack has none of them and a caller asking for the
        energy track of a v1 row should get "there is none", not an error.
        The pauses come back empty for the same reason.
        """
        out = {}
        for key, name in packfmt.FEATURE_FILES.items():
            m = self.extra.get(name)
            if m is None or name not in r:
                out[key] = np.zeros(0, np.float32)
                continue
            off, n = r[name]
            out[key] = m[off: off + n].astype("float32")
        # The pause file is keyed by the row's own offsets, so the lookup
        # works for a row read straight out of rows.jsonl as well as one read
        # through this class.
        pauses = self.pauses.get((r.get("off", -1), r.get("n", -1)), [])
        return packfmt.Features(out["energy"], out["voiced"], out["tilt"], out["f0b"], pauses)
