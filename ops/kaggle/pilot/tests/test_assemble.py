"""Tests for the Kaggle pilot kernel assembly (ops/kaggle/pilot/assemble.py).

No network, no Kaggle: verifies the packaging contract — metadata shape,
embedded module completeness and syntax, rendered-kernel invariants, and the
push command. The kernel's runtime behavior (GPU, downloads, training) is
only verifiable on Kaggle itself.
"""

from __future__ import annotations

import ast
import json
import sys
from pathlib import Path

import pytest

OPS_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(OPS_DIR))
sys.path.insert(0, str(REPO_ROOT))

import importlib.util  # noqa: E402

# Load this directory's assemble.py by path: the other ops test dirs import a
# same-named module, so a plain `import assemble` collides in one pytest run.
_spec = importlib.util.spec_from_file_location("pilot_assemble", OPS_DIR / "assemble.py")
assemble = importlib.util.module_from_spec(_spec)
sys.modules["pilot_assemble"] = assemble
_spec.loader.exec_module(assemble)


def test_metadata_contract():
    meta = assemble.metadata_dict()
    assert meta["id"] == "joqsocjoq/tiny-tts-training-pilot"
    assert meta["kernel_type"] == "script"
    assert meta["is_private"] is True
    assert meta["enable_gpu"] is True
    assert meta["machine_shape"] == "NvidiaTeslaT4"
    assert meta["enable_internet"] is True
    json.dumps(meta)  # must be JSON-serializable as-is


def test_embedded_modules_all_present_and_parse():
    sources = assemble.read_module_sources()
    assert set(sources) == set(assemble.EMBEDDED_MODULES)
    for name, source in sources.items():
        ast.parse(source, filename=name)
    # The overlay must carry the real pilot entrypoint and the fork glue.
    assert "def main" in sources["pilot.py"]
    assert "FORK_PIN" in sources["pocket.py"]
    assert "build_shard" in sources["shardprep.py"]


def test_kernel_source_renders_completely():
    kernel = assemble.kernel_source()
    ast.parse(kernel)  # rendered kernel is valid Python
    assert "__EMBEDDED_TRAINING_MODULES__" not in kernel
    assert "796abfa0037a4172e9334566b3cfbf6df8eec240" in kernel
    assert "/kaggle/working" in kernel
    assert "--kill-resume-drill" in kernel
    assert '"--steps", "100"' in kernel
    assert '"--batch-size", "8"' in kernel
    assert "NvidiaTeslaT4" not in kernel  # shape lives in metadata, not the script
    # Every embedded module appears in the kernel source (as repr'd dict values).
    for name in assemble.EMBEDDED_MODULES:
        assert repr(assemble.read_module_sources()[name]) in kernel, name


def test_kernel_writes_measurements_to_files():
    """Plumbing doc: stdout is only a JSONL log stream; measurements go to files."""
    kernel = assemble.kernel_source()
    assert "train_log.jsonl" in kernel
    assert "pilot_report.json" in kernel
    assert "run_summary.json" in kernel
    assert "PILOT-KERNEL" in kernel  # coarse stdout markers only


def test_kernel_gpu_assertion_and_wall_backstop():
    kernel = assemble.kernel_source()
    assert "nvidia-smi" in kernel
    assert '"--max-seconds", "2100"' in kernel


def test_assemble_into_directory(tmp_path):
    result = assemble.assemble(tmp_path / "kernel")
    kernel = (tmp_path / "kernel" / "kernel.py").read_text()
    meta = json.loads((tmp_path / "kernel" / "kernel-metadata.json").read_text())
    ast.parse(kernel)
    assert meta["id"] == assemble.KERNEL_ID
    assert result["kernel_bytes"] == len(kernel)


def test_push_command_uses_env_credentials():
    cmd = assemble.push_command(Path("/tmp/kernel"))
    assert cmd.startswith("cd /tmp/kernel")
    assert "kaggle kernels push -p ." in cmd
    assert ".env" in cmd  # KAGGLE_API_TOKEN sourced, never printed
    assert "KAGGLE_API_TOKEN=" not in cmd


def test_fork_pin_matches_glue():
    from training import pocket

    template = (assemble.PILOT_DIR / "kernel_template.py").read_text()
    assert pocket.FORK_PIN in template


def test_pilot_argv_includes_fork_path():
    """The kernel must pass --fork-path to the pilot subprocess so it uses
    the bootstrapped fork at /kaggle/working/pocket-tts-fork, not the default
    cache. Regression for: argv shows --fork_path null and fork validation
    fails looking in /root/.cache/tiny-tts/pocket-tts-fork."""
    kernel = assemble.kernel_source()
    # The template uses str(FORK_DIR) in PILOT_ARGV, which expands at runtime
    assert '"--fork-path", str(FORK_DIR)' in kernel or "'--fork-path', str(FORK_DIR)" in kernel
    # And FORK_DIR must be defined as the working directory path
    assert 'FORK_DIR = WORKING / "pocket-tts-fork"' in kernel


def test_build_directory_is_fresh(tmp_path):
    """The committed build/ must byte-match a fresh assembly.

    Regression net for the 2026-12-22 incident: kernel_template.py was fixed
    (f2306d1) but build/kernel.py was never regenerated, so two pushed kernel
    versions executed the stale pre-fix bytes and failed identically. The
    pushed artifact is build/, not the template, so freshness of build/ is
    the invariant that matters.
    """
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from assemble import assemble

    assemble(tmp_path)
    current = (Path(__file__).resolve().parents[1] / "build" / "kernel.py").read_text()
    regenerated = (tmp_path / "kernel.py").read_text()
    assert current == regenerated, (
        "ops/kaggle/pilot/build/kernel.py is stale: regenerate with "
        "python ops/kaggle/pilot/assemble.py and commit the result"
    )
