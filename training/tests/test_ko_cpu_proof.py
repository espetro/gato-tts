"""CPU proofs for the ko train kernel's two novel behaviors.

Pinned from docs/research/2026-12-22-ko-train-cpu-proof.md:

1. ``reset_text_embedding`` warm-start: the real ``builders.build_models``
   path (builders.py:199-220) runs on CPU against the english.yaml donor
   with the ko tokenizer override — the donor's ``conditioner.embed.*`` rows
   are dropped and re-initialized while every other flow_lm tensor lands
   bit-identical.
2. kresnik hangul alignment: the real ``training.scripts.align_data`` runs
   the kresnik wav2vec2 CTC model on three real zeroth_korean flac fixtures
   and produces non-empty, monotonic word boundaries with zero skips.

Both tests need their model weights already in the HF cache (the proofs
were executed 2026-12-22; see the evidence note for the download commands).
They skip rather than download: ~1.5 GB of weights is a venue concern, not
a unit-test concern (AGENTS.md hard rule 6).
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from training.tests.test_pocket_glue import _overlay_dir

FIXTURES = Path(__file__).parent / "fixtures" / "ko_zeroth"

ENGLISH_WEIGHTS = (
    "kyutai/pocket-tts-without-voice-cloning",
    "languages/english/model.safetensors",
    "a7056f505a4a8ca72d8b5fb1440071d6f1a35739",
)
KRESNIK_REPO = "kresnik/wav2vec2-large-xlsr-korean"


def _cached(repo_id: str, filename: str, revision: str | None = None) -> bool:
    from huggingface_hub import try_to_load_from_cache

    hit = try_to_load_from_cache(repo_id, filename, revision=revision)
    return isinstance(hit, str) and Path(hit).exists()


def _weights_mirror_rewrite(config_path: Path) -> None:
    """The kernel's weights_path swap (kernel_template.py:163-191), applied
    to the overlay copy so the gated kyutai/pocket-tts URL becomes the
    byte-identical public twin before anything resolves it."""
    lines = config_path.read_text().splitlines(keepends=True)
    mirror = next(
        line.split(":", 1)[1].strip()
        for line in lines
        if line.startswith("weights_path_without_voice_cloning:")
    )
    config_path.write_text("".join(
        f"weights_path: {mirror}\n" if line.startswith("weights_path:") else line
        for line in lines
    ))


def test_reset_text_embedding_executes_on_cpu(tmp_path):
    overlay = _overlay_dir(tmp_path)
    repo_id, filename, revision = ENGLISH_WEIGHTS
    if not _cached(repo_id, filename, revision):
        pytest.skip(
            "english donor weights not in HF cache; see "
            "docs/research/2026-12-22-ko-train-cpu-proof.md for the fetch"
        )
    _weights_mirror_rewrite(overlay / "pocket_tts/config/english.yaml")
    code = r'''
import os, sys
sys.path.insert(0, OVERLAY)
os.chdir(OVERLAY)
import training.pocket as glue
from pathlib import Path
modules = glue.load_fork_modules(Path(OVERLAY))
args = glue.build_ko_finetune_args(
    modules, "/tmp/ko-proof-manifest.jsonl",
    ["안녕하세요."], "/tmp/ko-proof-run")
assert args.reset_text_embedding is True
assert args.start_from_pretrained is True

import torch
from huggingface_hub import hf_hub_download
from safetensors import safe_open
model, mimi, config = modules.builders.build_models(args)

# Donor tensors, straight from the safetensors the kernel downloads.
snap = hf_hub_download(REPO_ID, FILENAME, revision=REVISION)
donor = {}
with safe_open(snap, "pt") as h:
    for k in h.keys():
        if k.startswith("flow_lm."):
            donor[k] = h.get_tensor(k).float()

sd = {k: v.float() for k, v in model.flow_lm.state_dict().items()}
# 1. The embed table kept its shape but NOT the donor's values: the reset ran.
d = donor["flow_lm.conditioner.embed.weight"]
m = sd["conditioner.embed.weight"]
assert d.shape == m.shape == (4001, 1024), (d.shape, m.shape)
assert not torch.equal(d, m), "embed still holds donor weights -- reset did not run"
# 2. Every other flow_lm tensor is the donor's, bit for bit: warm start intact.
model_fl = {"flow_lm." + k: v for k, v in sd.items()}
checked = 0
for k, v in donor.items():
    if k.startswith("flow_lm.conditioner.embed."):
        continue
    assert k in model_fl, f"warm-start dropped {k}"
    assert torch.equal(model_fl[k], v), f"warm-start corrupted {k}"
    checked += 1
assert checked > 100, checked
# 3. The ko tokenizer is what the conditioner actually loaded.
tok = model.flow_lm.conditioner.tokenizer
assert type(tok).__name__ == "JsonTokenizer", type(tok).__name__
ids = tok.encode("안녕하세요")
assert ids and max(ids) < 4001, ids
print(f"reset proof ok: embed fresh, {checked} donor tensors intact, ko tokenizer live")
'''
    code = (code
            .replace("OVERLAY", repr(str(overlay)))
            .replace("REPO_ID", repr(repo_id))
            .replace("FILENAME", repr(filename))
            .replace("REVISION", repr(revision)))
    result = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True, text=True, timeout=1800,
        env={**os.environ, "HF_HUB_OFFLINE": "1"},
    )
    assert result.returncode == 0, result.stderr[-4000:]
    assert "reset proof ok" in result.stdout


def test_kresnik_hangul_alignment_on_cpu(tmp_path):
    overlay = _overlay_dir(tmp_path)
    if not (_cached(KRESNIK_REPO, "pytorch_model.bin")
            or _cached(KRESNIK_REPO, "model.safetensors")):
        pytest.skip(
            "kresnik aligner weights not in HF cache; see "
            "docs/research/2026-12-22-ko-train-cpu-proof.md for the fetch"
        )
    # Manifest with fixture-relative audio paths (the committed manifest
    # records the harvesting machine's absolute paths).
    manifest = tmp_path / "manifest.jsonl"
    rows = []
    for line in (FIXTURES / "manifest.jsonl").read_text().splitlines():
        row = json.loads(line)
        row["path"] = str(FIXTURES / Path(row["path"]).name)
        rows.append(row)
    manifest.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    out = tmp_path / "aligned.jsonl"
    env = {**os.environ, "HF_HUB_OFFLINE": "1", "PYTHONPATH": str(overlay)}
    result = subprocess.run(
        [sys.executable, "-m", "training.scripts.align_data",
         str(manifest), str(out),
         "--device", "cpu", "--model", KRESNIK_REPO, "--batch-size", "2"],
        capture_output=True, text=True, timeout=1800, env=env,
        cwd=overlay,
    )
    assert result.returncode == 0, result.stderr[-4000:]
    assert "skipped=0" in result.stderr + result.stdout

    entries = [json.loads(line) for line in out.read_text().splitlines()]
    assert len(entries) == len(rows)
    for entry in entries:
        words = entry["words"]
        assert len(words) >= 5, entry["path"]
        starts = [w["start"] for w in words]
        ends = [w["end"] for w in words]
        assert all(b >= a for a, b in zip(starts, starts[1:])), "non-monotonic starts"
        assert all(e > s for e, s in zip(ends, starts)), "non-positive span"
        assert ends[-1] <= entry["duration"] + 0.05
        assert all(isinstance(w["word"], str) and w["word"] for w in words)
