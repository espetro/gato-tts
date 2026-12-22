"""Regression pins for the zeroed-mimi-encoder export defect.

Root cause (docs/research note in the 2026-12-23 fix commit): the tokenless
Kaggle path resolves kyutai/pocket-tts-without-voice-cloning, which ships all
42 mimi.encoder*/mimi.encoder_transformer* tensors ALL-ZERO. The strict load
accepts zeros and the export dumps mimi.state_dict() verbatim, so the trained
artifact carried a dead voice-prompt encoder (es proof readout WER 0.99/1.0).

These tests build the REAL MimiModel from the fork config on CPU (no weights
download), zero its encoder to reproduce the twin's signature, and pin the
repair: transplant restores the exact committed stock tensors, the encoder
can never again pass through all-zero silently, and the pocket export format
carries nonzero encoder tensors.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from training import pocket

FORK = pocket.resolve_fork()
SPANISH_YAML = FORK / "pocket_tts" / "config" / "spanish.yaml"
REPO = Path(__file__).resolve().parents[2]




def _build_mimi():
    if not SPANISH_YAML.exists():
        pytest.skip("pinned fork cache not cloned on this machine")
    import sys

    if str(FORK) not in sys.path:
        sys.path.insert(0, str(FORK))
    import torch
    from pocket_tts.models.mimi import build_mimi
    from pocket_tts.utils.config import load_config

    cfg = load_config(str(SPANISH_YAML))
    mimi = build_mimi(cfg.mimi)
    return mimi, torch


def _zero_encoder(mimi, torch):
    sd = mimi.state_dict()
    zeros = {k: torch.zeros_like(v) for k, v in sd.items() if k.startswith("encoder")}
    mimi.load_state_dict(zeros, strict=False)


def test_zero_signature_detected_and_transplanted():
    mimi, torch = _build_mimi()
    _zero_encoder(mimi, torch)
    assert pocket.mimi_encoder_is_zero(mimi)

    state = pocket.ensure_mimi_encoder(mimi)
    assert state.startswith("transplanted")
    assert not pocket.mimi_encoder_is_zero(mimi)

    # the transplanted tensors are exactly the committed stock values
    from safetensors import safe_open

    with safe_open(str(pocket.MIMI_ENCODER_ASSET), framework="pt") as f:
        blob = {k: f.get_tensor(k) for k in f.keys()}
    current = {k: v for k, v in mimi.state_dict().items() if k in blob}
    assert current.keys() == blob.keys()
    for k, v in blob.items():
        assert torch.equal(current[k], v), f"transplant mismatch at {k}"


def test_intact_encoder_passes_through():
    mimi, _ = _build_mimi()
    # fresh construction is randomly initialized -> nonzero -> no transplant
    assert not pocket.mimi_encoder_is_zero(mimi)
    assert pocket.ensure_mimi_encoder(mimi) == "intact"


def test_missing_asset_fails_loud(monkeypatch):
    mimi, torch = _build_mimi()
    _zero_encoder(mimi, torch)
    monkeypatch.setattr(pocket, "MIMI_ENCODER_ASSET", Path("/nonexistent/mimi.safetensors"))
    with pytest.raises(pocket.ForkError, match="transplant asset is missing"):
        pocket.ensure_mimi_encoder(mimi)


def test_export_carries_nonzero_encoder(tmp_path):
    """The pocket export format must carry real frozen encoder tensors —
    the exact wiring that produced the zeroed artifact. Runs in the venue
    overlay (the fork owns the `training` package name)."""
    if not SPANISH_YAML.exists():
        pytest.skip("pinned fork cache not cloned on this machine")
    import shutil
    import subprocess
    import sys

    overlay = tmp_path / "overlay"
    shutil.copytree(FORK / "training", overlay / "training")
    shutil.copytree(FORK / "pocket_tts", overlay / "pocket_tts")
    for module in ("pocket.py",):
        (overlay / "training" / module).write_text(
            (REPO / "training" / module).read_text())
    shutil.copytree(REPO / "training" / "assets", overlay / "training" / "assets")

    code = r'''
import sys
sys.path.insert(0, %r)
import torch
from pocket_tts.models.mimi import build_mimi
from pocket_tts.utils.config import load_config
from training import pocket
from training.checkpointing import export_pocket_safetensors
from types import SimpleNamespace

mimi = build_mimi(load_config(%r).mimi)
sd = mimi.state_dict()
mimi.load_state_dict({k: torch.zeros_like(v) for k, v in sd.items()
                      if k.startswith("encoder")}, strict=False)
assert pocket.mimi_encoder_is_zero(mimi)
pocket.ensure_mimi_encoder(mimi)
out = %r
export_pocket_safetensors(out, SimpleNamespace(state_dict=lambda: {}), mimi, ema=None)
from safetensors import safe_open
with safe_open(str(out), framework="pt") as f:
    enc = [k for k in f.keys() if ".encoder" in k]
    assert enc, "export carried no encoder tensors"
    for k in enc:
        assert torch.count_nonzero(f.get_tensor(k)).item() > 0, k
print("export carries real encoder: %%d tensors" %% len(enc))
''' % (str(overlay), str(SPANISH_YAML), str(tmp_path / "model.safetensors"))

    result = subprocess.run([sys.executable, "-c", code],
                            capture_output=True, text=True, timeout=300,
                            cwd=str(overlay))
    assert result.returncode == 0, result.stderr
    assert "export carries real encoder" in result.stdout


def test_provenance_sidecar_matches_asset():
    import json

    prov = json.loads(
        (REPO / "training" / "assets" / "mimi_encoder.provenance.json").read_text())
    import hashlib

    digest = hashlib.sha256(
        (REPO / "training" / "assets" / "mimi_encoder.safetensors").read_bytes()
    ).hexdigest()
    assert prov["sha256"] == digest
    assert prov["tensor_count"] == 42
