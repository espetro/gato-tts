"""Regression tests for the Kaggle ASR lane wiring (ops/kaggle/asr-lane/).

No network, no Kaggle: verifies the kernel/dataset metadata contract, the
packaged dataset layout, find_manifests()/load_jobs() path discovery, and
the push preflight that gates `kernels push` on dataset readiness.

Regression for 2026-12-22: the lane ran with an EMPTY /kaggle/input because
the kernel was pushed while the dataset version was still processing, and
the old find_input_dir() only looked one level deep with a bare error.
2026-12-22 (multi-model): the lane now covers four eval runs per kernel
push, one manifest subdirectory each, and transcribes with both Qwen
sizes; utterance_ids collide across runs, so outputs are per-slug files.
"""

from __future__ import annotations

import ast
import json
import re
import sys
from pathlib import Path

import pytest

LANE = Path(__file__).resolve().parents[1]
KERNEL_DIR = LANE / "kernel"
DATASET_DIR = LANE / "dataset-models"
PIPER_DATASET_DIR = LANE / "dataset"
sys.path.insert(0, str(KERNEL_DIR))

import kernel  # noqa: E402

DATASET_SLUG = "tiny-tts-asr-audio-en-models"
DATASET_REF = f"joqsocjoq/{DATASET_SLUG}"
MODEL_SLUGS = ["kitten-nano", "kitten-pico", "phonon-31m", "pocket"]  # sorted glob order
SLUG_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*/[A-Za-z0-9][A-Za-z0-9._-]*$")


def _meta():
    return json.loads((KERNEL_DIR / "kernel-metadata.json").read_text())


def _dataset_meta():
    return json.loads((DATASET_DIR / "dataset-metadata.json").read_text())


def test_kernel_metadata_shape():
    meta = _meta()
    assert SLUG_RE.match(meta["id"]), meta["id"]
    assert meta["id"].split("/")[0] == meta["id"].split("/")[0].lower()
    assert meta["kernel_type"] == "script"
    assert meta["language"] == "python"
    assert meta["is_private"] is True
    assert meta["enable_gpu"] is True
    assert meta["machine_shape"] == "NvidiaTeslaT4"
    assert meta["enable_internet"] is True
    assert meta["code_file"] == "kernel.py"
    assert (KERNEL_DIR / meta["code_file"]).is_file()


def test_dataset_sources_are_owner_slug_refs():
    """dataset_sources entries must be `owner/slug` refs that exist as a
    dataset-metadata id; a typo or bare slug mounts nothing at runtime."""
    meta = _meta()
    assert meta["dataset_sources"], "ASR lane requires its audio dataset"
    for source in meta["dataset_sources"]:
        assert SLUG_RE.match(source), source
        assert source.count("/") == 1
    assert _dataset_meta()["id"] in meta["dataset_sources"]


def test_dataset_metadata_id_matches_kernel_source():
    dmeta = _dataset_meta()
    assert dmeta["id"] == DATASET_REF
    assert dmeta["title"] == DATASET_SLUG


def test_kernel_source_parses_and_finds_manifests_recursively():
    source = (KERNEL_DIR / "kernel.py").read_text()
    ast.parse(source)
    assert "def find_manifests" in source
    assert '"**/manifest.jsonl"' in source or "'**/manifest.jsonl'" in source


def test_kernel_covers_both_qwen_sizes_by_default():
    source = (KERNEL_DIR / "kernel.py").read_text()
    assert '"0.6b"' in source and '"1.7b"' in source
    assert "QWEN_ASR_SIZES" in source
    assert "transcripts-{job['slug']}-{size}.jsonl" in source or "transcripts-" in source


def test_find_manifests_finds_per_model_subdirs(tmp_path):
    for slug in MODEL_SLUGS:
        d = tmp_path / DATASET_SLUG / slug
        (d / "audio").mkdir(parents=True)
        (d / "manifest.jsonl").write_text("{}\n")
    found = kernel.find_manifests(tmp_path)
    assert [p.parent.name for p in found] == MODEL_SLUGS


def test_find_manifests_finds_flat_piper_layout(tmp_path):
    """The original piper dataset keeps manifest.jsonl + audio/ at the
    dataset root; discovery must still cover it."""
    data = tmp_path / "tiny-tts-asr-audio-en-piper"
    (data / "audio").mkdir(parents=True)
    (data / "manifest.jsonl").write_text("{}\n")
    found = kernel.find_manifests(tmp_path)
    assert found == [data / "manifest.jsonl"]


def test_find_manifests_finds_nested_manifest(tmp_path):
    """Kaggle can nest mounts (e.g. an extra wrapper dir); discovery must
    not assume exactly /kaggle/input/<slug>/<model>/manifest.jsonl."""
    d = tmp_path / "wrapper" / DATASET_SLUG / "kitten-pico"
    d.mkdir(parents=True)
    (d / "manifest.jsonl").write_text("{}\n")
    found = kernel.find_manifests(tmp_path)
    assert found == [d / "manifest.jsonl"]


def test_find_manifests_missing_root_and_manifest(tmp_path):
    with pytest.raises(RuntimeError, match="does not exist"):
        kernel.find_manifests(tmp_path / "nope")
    (tmp_path / "other-dataset").mkdir()
    (tmp_path / "other-dataset" / "readme.txt").write_text("x")
    with pytest.raises(RuntimeError, match="no manifest.jsonl"):
        kernel.find_manifests(tmp_path)


def test_load_jobs_resolves_slug_audio_and_rows(tmp_path):
    for slug in MODEL_SLUGS:
        d = tmp_path / DATASET_SLUG / slug
        (d / "audio").mkdir(parents=True)
        (d / "manifest.jsonl").write_text(
            json.dumps({"utterance_id": f"{slug}-u1", "audio_path": f"/x/audio/{slug}-u1.wav", "lang": "en"}) + "\n"
        )
        (d / "audio" / f"{slug}-u1.wav").write_bytes(b"RIFF")
    jobs = kernel.load_jobs(tmp_path)
    assert [j["slug"] for j in jobs] == MODEL_SLUGS
    for job in jobs:
        assert job["audio_dir"] == tmp_path / DATASET_SLUG / job["slug"] / "audio"
        assert job["rows"][0]["utterance_id"] == f"{job['slug']}-u1"


def test_packaged_dataset_layout_matches_manifests():
    """The local dataset dir staged for upload must carry one
    <slug>/manifest.jsonl + <slug>/audio/ tree per eval run, and every
    manifest audio basename must be packaged."""
    found = sorted(DATASET_DIR.glob("*/manifest.jsonl"))
    assert [p.parent.name for p in found] == MODEL_SLUGS
    for manifest in found:
        rows = [json.loads(l) for l in manifest.read_text().splitlines() if l.strip()]
        assert rows, f"empty manifest {manifest}"
        for row in rows:
            wav = manifest.parent / "audio" / Path(row["audio_path"]).name
            assert wav.is_file(), f"missing packaged audio for {row['utterance_id']}: {wav}"


def test_piper_dataset_still_present_for_reproducibility():
    """The original piper dataset dir stays in the repo so the first lane
    run remains reproducible; the kernel no longer mounts it."""
    assert (PIPER_DATASET_DIR / "manifest.jsonl").is_file()
    assert "tiny-tts-asr-audio-en-piper" not in _meta()["dataset_sources"]


def test_push_script_gates_on_dataset_ready():
    """push.sh must poll `kaggle datasets status` for ready before pushing;
    pushing while the dataset version is still processing mounts an empty
    /kaggle/input (the 2026-12-22 failure)."""
    push = (LANE / "push.sh").read_text()
    assert "datasets status" in push
    assert "kernels push" in push
    assert "ready" in push
    assert push.index("datasets status") < push.index("kernels push")
