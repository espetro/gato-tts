"""Regression tests for the Kaggle ASR lane wiring (ops/kaggle/asr-lane/).

No network, no Kaggle: verifies the kernel/dataset metadata contract, the
packaged dataset layout, find_input_dir() path discovery, and the push
preflight that gates `kernels push` on dataset readiness.

Regression for 2026-12-22: the lane ran with an EMPTY /kaggle/input because
the kernel was pushed while the dataset version was still processing, and
the old find_input_dir() only looked one level deep with a bare error.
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
DATASET_DIR = LANE / "dataset"
sys.path.insert(0, str(KERNEL_DIR))

import kernel  # noqa: E402

DATASET_SLUG = "tiny-tts-asr-audio-en-piper"
DATASET_REF = f"joqsocjoq/{DATASET_SLUG}"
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


def test_kernel_source_parses_and_finds_input_recursively():
    source = (KERNEL_DIR / "kernel.py").read_text()
    ast.parse(source)
    assert "def find_input_dir" in source
    assert '"**/manifest.jsonl"' in source or "'**/manifest.jsonl'" in source


def test_find_input_dir_finds_dataset_slug_mount(tmp_path):
    data = tmp_path / DATASET_SLUG
    (data / "audio").mkdir(parents=True)
    (data / "manifest.jsonl").write_text("{}\n")
    assert kernel.find_input_dir(tmp_path) == data


def test_find_input_dir_finds_nested_manifest(tmp_path):
    """Kaggle can nest mounts (e.g. an extra wrapper dir or zip extraction);
    discovery must not assume exactly /kaggle/input/<slug>/manifest.jsonl."""
    data = tmp_path / "wrapper" / DATASET_SLUG
    data.mkdir(parents=True)
    (data / "manifest.jsonl").write_text("{}\n")
    assert kernel.find_input_dir(tmp_path) == data


def test_find_input_dir_finds_manifest_at_input_root(tmp_path):
    (tmp_path / "manifest.jsonl").write_text("{}\n")
    assert kernel.find_input_dir(tmp_path) == tmp_path


def test_find_input_dir_missing_root_and_manifest(tmp_path):
    with pytest.raises(RuntimeError, match="does not exist"):
        kernel.find_input_dir(tmp_path / "nope")
    (tmp_path / "other-dataset").mkdir()
    (tmp_path / "other-dataset" / "readme.txt").write_text("x")
    with pytest.raises(RuntimeError, match="no manifest.jsonl"):
        kernel.find_input_dir(tmp_path)


def test_packaged_dataset_layout_matches_manifest():
    """The local dataset dir staged for upload must carry manifest.jsonl at
    its root and every manifest audio basename under audio/."""
    manifest = DATASET_DIR / "manifest.jsonl"
    assert manifest.is_file()
    rows = [json.loads(l) for l in manifest.read_text().splitlines() if l.strip()]
    assert rows, "empty manifest"
    for row in rows:
        wav = DATASET_DIR / "audio" / Path(row["audio_path"]).name
        assert wav.is_file(), f"missing packaged audio for {row['utterance_id']}: {wav}"


def test_push_script_gates_on_dataset_ready():
    """push.sh must poll `kaggle datasets status` for ready before pushing;
    pushing while the dataset version is still processing mounts an empty
    /kaggle/input (the 2026-12-22 failure)."""
    push = (LANE / "push.sh").read_text()
    assert "datasets status" in push
    assert "kernels push" in push
    assert "ready" in push
    assert push.index("datasets status") < push.index("kernels push")
