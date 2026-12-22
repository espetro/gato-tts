"""Assembly contract tests for the shard-build kernel."""

from __future__ import annotations

import ast
import json
import sys
from pathlib import Path

KERNEL_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(KERNEL_DIR))

import assemble  # noqa: E402

BUILD = KERNEL_DIR / "build"


def test_metadata_is_cpu_private_internet():
    meta = assemble.metadata_dict()
    assert meta["id"] == "joqsocjoq/tiny-tts-shard-build-es"
    assert meta["enable_gpu"] is False
    assert meta["enable_tpu"] is False
    assert meta["enable_internet"] is True
    assert meta["is_private"] is True
    assert meta["kernel_type"] == "script"


def test_rendered_kernel_parses_and_embeds_current_shardprep():
    kernel = assemble.kernel_source()
    tree = ast.parse(kernel)
    assert "__EMBEDDED_SHARDPREP__" not in kernel, "marker must be replaced"
    repo_shardprep = (assemble.REPO_ROOT / "training" / "shardprep.py").read_text()
    embedded = None
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(
            isinstance(t, ast.Name) and t.id == "EMBEDDED_FILES" for t in node.targets
        ):
            embedded = ast.literal_eval(node.value)
    assert embedded is not None
    assert embedded["shardprep.py"] == repo_shardprep, (
        "kernel must embed the current training/shardprep.py; rerun assemble.py"
    )


def test_kernel_targets_mls_spanish_seed_zero():
    kernel = assemble.kernel_source()
    tree = ast.parse(kernel)
    assigns = {}
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name):
                    try:
                        assigns[target.id] = ast.literal_eval(node.value)
                    except Exception:
                        pass
    assert assigns["CORPUS"] == "mls"
    assert assigns["LANG"] == "es"
    assert assigns["SEED"] == 0
    assert assigns["LIMIT"] == 320


def test_committed_build_matches_assembly():
    """The committed build/ directory must be the current assembly output."""
    if not (BUILD / "kernel.py").exists():
        import pytest

        pytest.skip("build/ not generated yet; run assemble.py")
    assert (BUILD / "kernel.py").read_text() == assemble.kernel_source()
    assert json.loads((BUILD / "kernel-metadata.json").read_text()) == assemble.metadata_dict()


def test_no_credentials_in_kernel():
    kernel = assemble.kernel_source()
    for forbidden in ("KAGGLE_KEY", "KAGGLE_USERNAME"):
        assert forbidden not in kernel
