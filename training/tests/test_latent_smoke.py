"""Latent-validity preflight smoke (void-training incident guard).

The es v4 run trained 3000 steps on ALL-ZERO Mimi latents produced by the
voice-cloning-stripped encoder twin; loss looked healthy, output was babble
(docs/research/2026-12-23-void-training-incident.md). latent_validity_smoke
must reject that store before the first optimizer step, on every leg.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch
from safetensors.torch import save_file

from training import pocket


def _write_store(tmp_path: Path, n_rows: int, kind: str) -> Path:
    """Fabricate an upstream-shape latents store: manifest jsonl + per-row
    safetensors under latents/<tag>/, exactly as precompute_manifest writes."""
    latents_dir = tmp_path / "latents" / "deadbeef"
    latents_dir.mkdir(parents=True)
    lines = []
    for i in range(n_rows):
        rel = f"latents/deadbeef/utt_{i:08d}.safetensors"
        if kind == "healthy":
            tensor = torch.randn(40 + i, 32) * 0.3
        elif kind == "zero":
            tensor = torch.zeros(40 + i, 32)
        elif kind == "constant":
            tensor = torch.full((40 + i, 32), 0.5)
        elif kind == "tiny":
            tensor = torch.randn(40 + i, 32) * 1e-9
        save_file({"latents": tensor}, str(tmp_path / rel))
        lines.append(json.dumps({
            "path": f"clip_{i}.wav", "duration": 3.0, "transcript": "hola",
            "latents_file": rel,
        }))
    manifest = tmp_path / "shard_manifest.aligned_latents.jsonl"
    manifest.write_text("\n".join(lines) + "\n")
    return manifest


def test_healthy_store_passes(tmp_path):
    manifest = _write_store(tmp_path, 16, "healthy")
    stats = pocket.latent_validity_smoke(manifest)
    assert stats["rows"] == 16
    assert stats["sampled"] == pocket.LATENT_SMOKE_ROWS
    assert stats["healthy"] == stats["sampled"]
    assert all(r["healthy"] and r["std"] > 0 for r in stats["per_row"])


def test_zero_latents_fail_loudly(tmp_path):
    """The incident signature: every sampled row exactly zero."""
    manifest = _write_store(tmp_path, 16, "zero")
    with pytest.raises(pocket.LatentValidityError, match="LATENT_VALIDITY_SMOKE_FAILED"):
        pocket.latent_validity_smoke(manifest)


def test_constant_latents_fail(tmp_path):
    """Nonzero but zero-variance latents are equally degenerate targets."""
    manifest = _write_store(tmp_path, 16, "constant")
    with pytest.raises(pocket.LatentValidityError, match="LATENT_VALIDITY_SMOKE_FAILED"):
        pocket.latent_validity_smoke(manifest)


def test_near_zero_noise_fails(tmp_path):
    manifest = _write_store(tmp_path, 16, "tiny")
    with pytest.raises(pocket.LatentValidityError):
        pocket.latent_validity_smoke(manifest)


def test_missing_latents_files_count_against(tmp_path):
    manifest = _write_store(tmp_path, 16, "healthy")
    for p in (tmp_path / "latents" / "deadbeef").glob("*.safetensors"):
        p.unlink()
    with pytest.raises(pocket.LatentValidityError, match="LATENT_VALIDITY_SMOKE_FAILED"):
        pocket.latent_validity_smoke(manifest)


def test_empty_manifest_fails(tmp_path):
    manifest = tmp_path / "empty_latents.jsonl"
    manifest.write_text("")
    with pytest.raises(pocket.LatentValidityError, match="empty"):
        pocket.latent_validity_smoke(manifest)


def test_small_manifest_still_sampled(tmp_path):
    manifest = _write_store(tmp_path, 3, "healthy")
    stats = pocket.latent_validity_smoke(manifest)
    assert stats["sampled"] == 3
    assert stats["healthy"] == 3


# The real void-training store, harvested from the es v4 kernel output. The
# pin reads a dedicated fixture path, NOT the live shard output dir: the
# shard dir is a working location that legitimately holds re-encoded healthy
# latents once training runs locally (2026-12-23 collision: a local MPS run
# re-encoded in place, unskipping the pin against a healthy store). Copy the
# incident manifest plus its latents/ subtree here to activate the pin; it
# skips otherwise. Zero-content latents are already covered synthetically by
# test_zero_latents_fail_loudly.
INCIDENT_LATENTS = (
    Path(__file__).resolve().parent
    / "fixtures/incident-es-v4/shard_manifest.aligned_latents.jsonl"
)


@pytest.mark.skipif(not INCIDENT_LATENTS.exists(),
                    reason="es v4 incident latents harvest not present")
def test_incident_store_rejected():
    with pytest.raises(pocket.LatentValidityError, match="LATENT_VALIDITY_SMOKE_FAILED"):
        pocket.latent_validity_smoke(INCIDENT_LATENTS)
