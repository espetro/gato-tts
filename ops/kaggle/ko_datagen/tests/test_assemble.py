"""Assembly contract tests for the ko datagen kernel."""

from __future__ import annotations

import ast
import importlib.util
import json
import sys
from pathlib import Path

KERNEL_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(KERNEL_DIR))

_spec = importlib.util.spec_from_file_location(
    "ko_datagen_assemble", KERNEL_DIR / "assemble.py")
assemble = importlib.util.module_from_spec(_spec)
sys.modules["ko_datagen_assemble"] = assemble
_spec.loader.exec_module(assemble)

BUILD = KERNEL_DIR / "build"


def test_metadata_is_gpu_private_internet():
    meta = assemble.metadata_dict()
    assert meta["id"] == "joqsocjoq/tiny-tts-ko-datagen"
    assert meta["enable_gpu"] is True
    assert meta["machine_shape"] == "NvidiaTeslaT4"
    assert meta["enable_internet"] is True
    assert meta["is_private"] is True
    assert meta["kernel_type"] == "script"


def test_rendered_kernel_parses_and_embeds_committed_modules():
    kernel = assemble.kernel_source()
    tree = ast.parse(kernel)
    assert "__EMBEDDED_TRAINING_MODULES__" not in kernel
    repo_sources = assemble.read_module_sources()
    embedded = None
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(
            isinstance(t, ast.Name) and t.id == "EMBEDDED_FILES"
            for t in node.targets
        ):
            embedded = ast.literal_eval(node.value)
    assert embedded is not None
    for name in ("__init__.py", "shardprep.py", "ko_datagen.py"):
        assert embedded[name] == repo_sources[name], (
            f"kernel must embed committed training/{name}; rerun assemble.py")


def test_kernel_contract_constants():
    kernel = assemble.kernel_source()
    for token in ('MODEL_ID = "Qwen/Qwen3-TTS-12Hz-0.6B-Base"',
                  "LIMIT = 320", "SEED = 0", "PART_PREFIX = \"train\"",
                  "WANT_VOICES = 12", "MAX_CER = 0.30",
                  "bf16 on T4"):
        assert token in kernel
    # dtype="auto" resolves cuda->bf16 inside ko_datagen; fp16 is banned on T4
    assert 'dtype="auto"' in kernel
    assert "fp16 is broken" in kernel


def test_committed_build_matches_assembly():
    if not (BUILD / "kernel.py").exists():
        import pytest
        pytest.skip("build/ not generated yet; run assemble.py")
    assert (BUILD / "kernel.py").read_text() == assemble.kernel_source()
    assert json.loads((BUILD / "kernel-metadata.json").read_text()) == \
        assemble.metadata_dict()


def test_kernel_enforces_the_wall_budget():
    kernel = assemble.kernel_source()
    assert 'deadline=marker_state["t0"] + WALL_BUDGET_S' in kernel
    assert 'mark("wall_budget_exceeded"' in kernel
    assert '"wall_budget_exceeded": result["wall_budget_exceeded"]' in kernel


def test_no_credentials_in_kernel():
    kernel = assemble.kernel_source()
    for forbidden in ("KAGGLE_KEY", "KAGGLE_USERNAME"):
        assert forbidden not in kernel
