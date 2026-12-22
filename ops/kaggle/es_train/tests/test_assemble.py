"""Tests for the Kaggle es fine-tune kernel assembly (ops/kaggle/es_train/assemble.py).

No network, no Kaggle: verifies the packaging contract — metadata shape,
embedded module completeness and syntax, rendered-kernel invariants (the
section-7 stage order and values), and the push command. Runtime behavior
(GPU, downloads, training) is only verifiable on Kaggle itself.
"""

from __future__ import annotations

import ast
import json
import sys
from pathlib import Path

import pytest

OPS_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(REPO_ROOT))

import importlib.util  # noqa: E402

# Load this directory's assemble.py by path: the pilot tests import a
# same-named module, so a plain `import assemble` would collide when both
# test dirs run in one pytest session.
_spec = importlib.util.spec_from_file_location("es_train_assemble", OPS_DIR / "assemble.py")
assemble = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(assemble)


def test_metadata_contract():
    meta = assemble.metadata_dict()
    assert meta["id"] == "joqsocjoq/tiny-tts-es-train"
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
    # The overlay must carry the es-finetune glue and the shard builder.
    assert "def main" in sources["pilot.py"]
    assert "FORK_PIN" in sources["pocket.py"]
    assert "build_es_finetune_args" in sources["pocket.py"]
    assert "build_shard_streaming" in sources["shardprep.py"]


def test_kernel_source_renders_completely():
    kernel = assemble.kernel_source()
    ast.parse(kernel)  # rendered kernel is valid Python
    assert "__EMBEDDED_TRAINING_MODULES__" not in kernel
    assert "796abfa0037a4172e9334566b3cfbf6df8eec240" in kernel
    assert "/kaggle/working" in kernel
    assert "NvidiaTeslaT4" not in kernel  # shape lives in metadata, not the script
    # Every embedded module appears in the kernel source (as repr'd dict values).
    for name in assemble.EMBEDDED_MODULES:
        assert repr(assemble.read_module_sources()[name]) in kernel, name


def test_kernel_stage_order_and_es_values():
    """The section-7 run shape: fork mirror rewrite before shard build, the
    es-finetune argv, and the corpus-delete pattern."""
    kernel = assemble.kernel_source()
    template = (assemble.ES_DIR / "kernel_template.py").read_text()
    assert "ES-KERNEL" in kernel  # coarse stdout markers only
    order = [
        "def bootstrap_fork",
        "def build_shard",
        "def write_finetune_overlay",
        "def run_training",
        "def publish_artifacts",
    ]
    positions = [template.index(name) for name in order]
    assert positions == sorted(positions), order
    main_body = template[template.index("def main"):]
    for stage in ("check_gpu()", "bootstrap_fork()", "build_shard()",
                  "write_finetune_overlay()", "run_training()",
                  "publish_artifacts("):
        assert stage in main_body, stage
    stage_order = [main_body.index(call) for call in
                   ("check_gpu()", "bootstrap_fork()", "build_shard()",
                    "write_finetune_overlay()", "run_training()",
                    "publish_artifacts(")]
    assert stage_order == sorted(stage_order)
    # v6 weights-mirror rewrite, required (HF is tokenless on Kaggle).
    assert "weights_path_without_voice_cloning" in kernel
    assert 'weights_path: {mirror}' in kernel
    # es shard: mls/es, limit 320, seed 0, streaming build, corpus deleted.
    assert 'get_spec("mls", "es")' in kernel
    assert "limit=320, seed=0" in kernel
    assert "build_shard_streaming" in kernel
    assert 'corpus.tar.gz").unlink(missing_ok=True)' in kernel
    # Training argv: the section-7 preset and knobs.
    assert '"--train-preset", "es-finetune"' in kernel
    assert '"--steps", "3000"' in kernel
    assert '"--batch-size", "8"' in kernel
    assert '"--grad-accum-steps", "8"' in kernel
    assert '"--ckpt-every", "500"' in kernel
    assert '"--keep", "3"' in kernel
    assert '"--seed", "0"' in kernel
    assert '"--sample-sentences-file", str(SENTENCES_FILE)' in kernel
    # Artifacts the coordinator collects.
    for artifact in ("train_log.jsonl", "pilot_report.json", "model.safetensors",
                     "run_summary.json", "shard_manifest.jsonl", "samples"):
        assert artifact in kernel


def test_earcheck_sentences_come_from_hardtext_es():
    suite = (REPO_ROOT / "eval" / "ttseval" / "suites" / "hardtext-es.jsonl")
    suite_texts = {json.loads(line)["text"]
                   for line in suite.read_text().splitlines()}
    template = (assemble.ES_DIR / "kernel_template.py").read_text()
    sentences_block = template[template.index("EARCHECK_SENTENCES = ["):template.index("]", template.index("EARCHECK_SENTENCES = ["))]
    sentences = [line.split('"')[1] for line in sentences_block.splitlines() if line.strip().startswith('"')]
    assert len(sentences) == 3
    for sentence in sentences:
        assert sentence in suite_texts, sentence


def test_wall_backstop_present():
    kernel = assemble.kernel_source()
    assert '"--max-seconds", TRAIN_MAX_SECONDS' in kernel
    assert 'TRAIN_MAX_SECONDS = "32400"' in kernel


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

    template = (assemble.ES_DIR / "kernel_template.py").read_text()
    assert pocket.FORK_PIN in template


def test_build_directory_is_fresh(tmp_path):
    """The committed build/ must byte-match a fresh assembly.

    The pushed artifact is build/, not the template, so freshness of build/
    is the invariant that matters (same incident as the pilot's freshness
    test: a fixed template with a stale build/ pushes pre-fix bytes).
    """
    assemble.assemble(tmp_path)
    current = (Path(__file__).resolve().parents[1] / "build" / "kernel.py").read_text()
    regenerated = (tmp_path / "kernel.py").read_text()
    assert current == regenerated, (
        "ops/kaggle/es_train/build/kernel.py is stale: regenerate with "
        "python ops/kaggle/es_train/assemble.py and commit the result"
    )
