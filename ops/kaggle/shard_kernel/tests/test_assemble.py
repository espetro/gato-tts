"""Assembly contract tests for the shard-build kernel."""

from __future__ import annotations

import ast
import json
import sys
from pathlib import Path

KERNEL_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(KERNEL_DIR))

import importlib.util  # noqa: E402

# Load this directory's assemble.py by path: the other ops test dirs import a
# same-named module, so a plain `import assemble` collides in one pytest run.
_spec = importlib.util.spec_from_file_location("shard_kernel_assemble", KERNEL_DIR / "assemble.py")
assemble = importlib.util.module_from_spec(_spec)
sys.modules["shard_kernel_assemble"] = assemble
_spec.loader.exec_module(assemble)

BUILD = KERNEL_DIR / "build"


def test_metadata_is_cpu_private_internet():
    meta = assemble.metadata_dict()
    assert meta["id"] == "joqsocjoq/tiny-tts-shard-build-es"
    assert meta["enable_gpu"] is False
    assert meta["enable_tpu"] is False
    assert meta["enable_internet"] is True
    assert meta["is_private"] is True
    assert meta["kernel_type"] == "script"


def test_rendered_kernel_parses_and_embeds_committed_shardprep():
    kernel = assemble.kernel_source()
    tree = ast.parse(kernel)
    assert "__EMBEDDED_SHARDPREP__" not in kernel, "marker must be replaced"
    # Embedded sources come from git HEAD, not the working tree: the committed
    # build/ is the pushed artifact, so a dirty training/ tree must not change
    # what a push runs (same invariant as the train-kernel assembler).
    repo_shardprep = assemble.read_module_sources()["shardprep.py"]
    embedded = None
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(
            isinstance(t, ast.Name) and t.id == "EMBEDDED_FILES" for t in node.targets
        ):
            embedded = ast.literal_eval(node.value)
    assert embedded is not None
    assert embedded["shardprep.py"] == repo_shardprep, (
        "kernel must embed the committed training/shardprep.py; rerun assemble.py"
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


def test_builder_is_chosen_by_corpus_size():
    """The German corpus does not fit the kernel disk (21.0 GB vs 29 GB), so
    it streams; the corpora that fit keep the download builder."""
    assert assemble.builder_for("de") == "reservoir"
    assert assemble.builder_for("es") == "streaming"
    assert assemble.builder_for("fr") == "streaming"
    assert assemble.builder_for("ko") == "streaming"


def test_de_kernel_uses_the_reservoir_builder():
    kernel = assemble.kernel_source("de")
    assert 'BUILDER = "reservoir"' in kernel
    assert "build_shard_reservoir" in kernel
    assert 'LANG = "de"' in kernel


def test_committed_build_de_matches_assembly():
    build_de = KERNEL_DIR / "build-de"
    if not (build_de / "kernel.py").exists():
        import pytest

        pytest.skip("build-de/ not generated yet; run assemble.py --lang de")
    assert (build_de / "kernel.py").read_text() == assemble.kernel_source("de")
    assert json.loads((build_de / "kernel-metadata.json").read_text()) == \
        assemble.metadata_dict("de")


def test_no_credentials_in_kernel():
    kernel = assemble.kernel_source()
    for forbidden in ("KAGGLE_KEY", "KAGGLE_USERNAME"):
        assert forbidden not in kernel
