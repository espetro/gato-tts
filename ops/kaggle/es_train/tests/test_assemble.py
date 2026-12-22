"""Tests for the Kaggle fine-tune kernel assembly (ops/kaggle/es_train/assemble.py).

No network, no Kaggle: verifies the packaging contract for all four
languages (es/fr/de/ko) — metadata shape, per-language knobs (corpus,
aligner, model config, train preset), ear-check sentences from the
hardtext suites, the ko flac transcode no-op, embedded module
completeness, and build-directory freshness. Runtime behavior (GPU,
downloads, training) is only verifiable on Kaggle itself.
"""

from __future__ import annotations

import ast
import importlib.util
import json
import sys
from pathlib import Path

import pytest

OPS_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(REPO_ROOT))

# Load this directory's assemble.py by path: the pilot tests import a
# same-named module, so a plain `import assemble` would collide when both
# test dirs run in one pytest session.
_spec = importlib.util.spec_from_file_location("es_train_assemble", OPS_DIR / "assemble.py")
assemble = importlib.util.module_from_spec(_spec)
sys.modules["es_train_assemble"] = assemble  # dataclasses resolves via sys.modules
_spec.loader.exec_module(assemble)

LANGS = ("es", "fr", "de", "ko")

EXPECTED_KNOBS = {
    "es": {"corpus": ('get_spec("mls", "es")', "mls", "es"),
           "aligner": "jonatasgrosman/wav2vec2-large-xlsr-53-spanish",
           "model_config": "pocket_tts/config/spanish.yaml",
           "preset": "es-finetune",
           "out_dir": "es_out", "run_config": "es_train_config.json"},
    "fr": {"corpus": ('get_spec("mls", "fr")', "mls", "fr"),
           "aligner": "jonatasgrosman/wav2vec2-large-xlsr-53-french",
           "model_config": "pocket_tts/config/french.yaml",
           "preset": "fr-finetune",
           "out_dir": "fr_out", "run_config": "fr_train_config.json"},
    "de": {"corpus": ('get_spec("mls", "de")', "mls", "de"),
           "aligner": "jonatasgrosman/wav2vec2-large-xlsr-53-german",
           "model_config": "pocket_tts/config/german.yaml",
           "preset": "de-finetune",
           "out_dir": "de_out", "run_config": "de_train_config.json"},
    "ko": {"corpus": ('get_spec("zeroth_korean", "ko")', "zeroth_korean", "ko"),
           "aligner": "kresnik/wav2vec2-large-xlsr-korean",
           "model_config": "pocket_tts/config/spanish.yaml",  # provisional
           "preset": "ko-finetune",
           "out_dir": "ko_out", "run_config": "ko_train_config.json"},
}


@pytest.mark.parametrize("lang", LANGS)
def test_metadata_contract(lang):
    meta = assemble.metadata_dict(lang)
    assert meta["id"] == f"joqsocjoq/tiny-tts-{lang}-train"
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


@pytest.mark.parametrize("lang", LANGS)
def test_kernel_source_renders_completely(lang):
    kernel = assemble.kernel_source(lang)
    ast.parse(kernel)  # rendered kernel is valid Python
    assert "%%LANG%%" not in kernel  # no unrendered template tokens
    assert "%%ALIGNER_MODEL%%" not in kernel
    assert "__EMBEDDED_TRAINING_MODULES__" not in kernel
    assert "796abfa0037a4172e9334566b3cfbf6df8eec240" in kernel
    assert "/kaggle/working" in kernel
    assert "NvidiaTeslaT4" not in kernel  # shape lives in metadata, not the script
    assert f"{lang.upper()}-KERNEL" in kernel  # coarse stdout markers
    for other in LANGS:
        if other != lang:
            assert f"{other.upper()}-KERNEL" not in kernel
    # Every embedded module appears in the kernel source (as repr'd dict values).
    for name in assemble.EMBEDDED_MODULES:
        assert repr(assemble.read_module_sources()[name]) in kernel, name


@pytest.mark.parametrize("lang", LANGS)
def test_per_language_knobs(lang):
    kernel = assemble.kernel_source(lang)
    knobs = EXPECTED_KNOBS[lang]
    corpus_expr, corpus_key, lang_code = knobs["corpus"]
    assert corpus_expr in kernel
    # The spec must exist in the shardprep registry (the kernel resolves the
    # URL at runtime, so only the registry lookup is checkable here).
    from training.shardprep import get_spec
    get_spec(corpus_key, lang_code)
    assert f'"--model", "{knobs["aligner"]}"' in kernel
    assert f'"model_config": "{knobs["model_config"]}"' in kernel
    assert f'"--train-preset", "{knobs["preset"]}"' in kernel
    assert f'WORKING / "{knobs["out_dir"]}"' in kernel
    assert f'WORKING / "{knobs["run_config"]}"' in kernel


@pytest.mark.parametrize("lang", LANGS)
def test_earcheck_sentences_come_from_hardtext_suite(lang):
    suite = (REPO_ROOT / "eval" / "ttseval" / "suites" / f"hardtext-{lang}.jsonl")
    rows = [json.loads(line) for line in suite.read_text().splitlines()]
    expected = []
    for category in assemble.EARCHECK_CATEGORIES:
        expected.append(next(r["text"] for r in rows if r["category"] == category))
    assert assemble.earcheck_sentences(lang) == expected
    kernel = assemble.kernel_source(lang)
    for sentence in expected:
        assert json.dumps(sentence, ensure_ascii=False) in kernel
    assert "EARCHECK_SENTENCES" in kernel


def test_ko_transcode_is_noop_for_flac():
    """Zeroth-Korean ships flac clips: the kernel must skip transcoding when
    no manifest row is opus, and keep the hard completeness check for opus
    corpora (MLS es/fr/de)."""
    ko_kernel = assemble.kernel_source("ko")
    assert 'mark("transcode_skipped", reason="clips already flac"' in ko_kernel
    assert "if not opus_rows:" in ko_kernel
    for lang in ("es", "fr", "de"):  # opus corpora keep the hard completeness check
        kernel = assemble.kernel_source(lang)
        assert 'mark("transcode_skipped"' in kernel  # the guard is runtime-conditional
        assert "if converted < 300:" in kernel


def test_kernel_stage_order_and_shared_values():
    """The section-7 run shape shared by all languages."""
    template = (assemble.MODULE_DIR / "kernel_template.py").read_text()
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
    stage_calls = ("check_gpu()", "bootstrap_fork()", "build_shard()",
                   "transcode_clips_to_flac()", "align_shard()",
                   "write_finetune_overlay()", "run_training()",
                   "publish_artifacts(")
    stage_order = [main_body.index(call) for call in stage_calls]
    assert stage_order == sorted(stage_order)
    kernel = assemble.kernel_source("es")
    # v6 weights-mirror rewrite, required (HF is tokenless on Kaggle).
    assert "weights_path_without_voice_cloning" in kernel
    assert 'weights_path: {mirror}' in kernel
    # Shared shard build: limit 320, seed 0, streaming build, corpus deleted.
    assert "limit=320, seed=0" in kernel
    assert "build_shard_streaming" in kernel
    assert 'corpus.tar.gz").unlink(missing_ok=True)' in kernel
    # Shared training knobs.
    for knob in ('"--steps", "3000"', '"--batch-size", "8"',
                 '"--grad-accum-steps", "8"', '"--ckpt-every", "500"',
                 '"--keep", "3"', '"--seed", "0"',
                 '"--sample-sentences-file", str(SENTENCES_FILE)'):
        assert knob in kernel, knob
    # Artifacts the coordinator collects.
    for artifact in ("train_log.jsonl", "pilot_report.json", "model.safetensors",
                     "run_summary.json", "shard_manifest.jsonl", "samples"):
        assert artifact in kernel


def test_ko_run_config_flags_provisional_model_config():
    kernel = assemble.kernel_source("ko")
    assert '"model_config_note"' in kernel
    assert "no released korean.yaml" in kernel
    es_kernel = assemble.kernel_source("es")
    assert '"model_config_note"' not in es_kernel


def test_wall_backstop_present():
    kernel = assemble.kernel_source("es")
    assert '"--max-seconds", TRAIN_MAX_SECONDS' in kernel
    assert 'TRAIN_MAX_SECONDS = "32400"' in kernel


@pytest.mark.parametrize("lang", LANGS)
def test_assemble_into_directory(lang, tmp_path):
    result = assemble.assemble(lang, tmp_path / lang)
    kernel = (tmp_path / lang / "kernel.py").read_text()
    meta = json.loads((tmp_path / lang / "kernel-metadata.json").read_text())
    ast.parse(kernel)
    assert meta["id"] == assemble.LANG_SPECS[lang].kernel_id
    assert result["kernel_bytes"] == len(kernel)


def test_push_command_uses_env_credentials():
    cmd = assemble.push_command(Path("/tmp/kernel"))
    assert cmd.startswith("cd /tmp/kernel")
    assert "kaggle kernels push -p ." in cmd
    assert ".env" in cmd  # KAGGLE_API_TOKEN sourced, never printed
    assert "KAGGLE_API_TOKEN=" not in cmd


def test_default_build_dirs_are_per_language():
    for lang in LANGS:
        spec = assemble.LANG_SPECS[lang]
        assert spec.default_build_dir == (
            OPS_DIR.parent / f"{lang}_train" / "build")


def test_fork_pin_matches_glue():
    from training import pocket

    template = (assemble.MODULE_DIR / "kernel_template.py").read_text()
    assert pocket.FORK_PIN in template


@pytest.mark.parametrize("lang", LANGS)
def test_build_directory_is_fresh(lang, tmp_path):
    """The committed build/ must byte-match a fresh assembly.

    The pushed artifact is build/, not the template, so freshness of build/
    is the invariant that matters (same incident as the pilot's freshness
    test: a fixed template with a stale build/ pushes pre-fix bytes).
    """
    assemble.assemble(lang, tmp_path)
    current = (OPS_DIR.parent / f"{lang}_train" / "build" / "kernel.py").read_text()
    regenerated = (tmp_path / "kernel.py").read_text()
    assert current == regenerated, (
        f"ops/kaggle/{lang}_train/build/kernel.py is stale: regenerate with "
        f"python ops/kaggle/es_train/assemble.py {lang} and commit the result"
    )
