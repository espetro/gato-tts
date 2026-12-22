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
import types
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
           # Cross-language fine-tune: english.yaml donor, not a released
           # korean.yaml (none exists at the fork pin).
           "model_config": "pocket_tts/config/english.yaml",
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


@pytest.mark.parametrize("shortfall", [True, False, None])
@pytest.mark.parametrize("relaxed", [True, False, None])
@pytest.mark.parametrize("lang", LANGS)
def test_shard_ready_marker_reports_balance_cap_relaxed(lang, relaxed, shortfall,
                                                        tmp_path,
                                                        monkeypatch):
    """Run the rendered build_shard with a stub builder and read its marker."""
    def build(spec, workdir, **kwargs):
        manifest = workdir / "shard_manifest.jsonl"
        manifest.write_text('{"duration": 2.0}\n')
        extra = {}
        if relaxed is not None:
            extra["balance_cap_relaxed"] = relaxed
        if shortfall is not None:
            extra["pool_shortfall"] = shortfall
        (workdir / "shard_manifest.provenance.json").write_text(json.dumps(extra))
        return {"manifest": str(manifest), "clips": 1, "spec": "stub"}

    stub = types.ModuleType("training.shardprep")
    stub.build_shard_reservoir = stub.build_shard_streaming = build
    stub.should_use_reservoir = lambda spec: False
    stub.get_spec = lambda *a: types.SimpleNamespace(
        corpus_name=lambda: "stub", license="x", url="x")
    monkeypatch.setitem(sys.modules, "training.shardprep", stub)
    monkeypatch.setattr(sys, "path", list(sys.path))

    tree = ast.parse(assemble.kernel_source(lang))
    function = next(n for n in tree.body
                    if isinstance(n, ast.FunctionDef) and n.name == "build_shard")
    marks = {}
    namespace = {"sys": sys, "json": json, "Path": Path, "SHARD_DIR": tmp_path,
                 "FORK_DIR": tmp_path, "SHARD_BUILDER": None,
                 "mark": lambda step, **fields: marks.setdefault(step, fields)}
    exec(compile(ast.Module([function], []), "kernel", "exec"), namespace)
    namespace["build_shard"]()
    assert marks["shard_ready"]["balance_cap_relaxed"] is relaxed
    assert marks["shard_ready"]["pool_shortfall"] is shortfall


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
    stage_calls = ("check_gpu()", "bootstrap_fork()", "%%SHARD_ACQUIRE%%",
                   "transcode_clips_to_flac()", "align_shard()",
                   "write_finetune_overlay()", "run_training()",
                   "publish_artifacts(")
    stage_order = [main_body.index(call) for call in stage_calls]
    assert stage_order == sorted(stage_order)
    kernel = assemble.kernel_source("es")
    # v6 weights-mirror rewrite, required (HF is tokenless on Kaggle).
    assert "weights_path_without_voice_cloning" in kernel
    assert 'weights_path: {mirror}' in kernel
    # Shared shard build: the proof limit 320, seed 0, the builder resolved by
    # the embedded module's policy, the staged corpus deleted.
    assert "limit=320," in kernel
    assert "seed=0" in kernel
    assert "should_use_reservoir" in kernel
    assert "build_shard_streaming" in kernel
    assert "build_shard_reservoir" in kernel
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


def _embedded_file_keys(kernel: str) -> set[str]:
    """The EMBEDDED_FILES dict keys of a rendered kernel (module + asset
    paths relative to the fork's training/ dir)."""
    for node in ast.walk(ast.parse(kernel)):
        if (isinstance(node, ast.Assign)
                and getattr(node.targets[0], "id", "") == "EMBEDDED_FILES"):
            return set(ast.literal_eval(node.value))
    raise AssertionError("kernel has no EMBEDDED_FILES assignment")


def test_ko_run_config_records_cross_language_recipe():
    """The ko run record must say what the preset actually does: english.yaml
    donor, tokenizer override, reset text embedding — not the stale
    'provisional spanish.yaml' note the refusing kernel carried."""
    kernel = assemble.kernel_source("ko")
    assert '"model_config": "pocket_tts/config/english.yaml"' in kernel
    assert '"model_config_note"' in kernel
    assert "english.yaml donor" in kernel
    assert '"reset_text_embedding": True' in kernel
    assert "ko_tokenizer.json" in kernel
    for lang in ("es", "fr", "de"):
        other = assemble.kernel_source(lang)
        assert '"model_config_note"' not in other
        assert '"reset_text_embedding"' not in other
        # The es/fr/de kernels embed the same pocket.py source, which names
        # the ko tokenizer path — what must NOT ship is the asset itself.
        assert "assets/ko/ko_tokenizer.json" not in _embedded_file_keys(other)


def test_ko_kernel_embeds_the_tokenizer_asset():
    """The ko preset's tokenizer_path override resolves inside the kernel at
    <fork>/training/assets/ko/ko_tokenizer.json; the assembler must embed the
    committed asset there (and only for ko — es/fr/de kernels stay lean)."""
    ko_kernel = assemble.kernel_source("ko")
    asset = (REPO_ROOT / "training" / "assets" / "ko" / "ko_tokenizer.json")
    assert asset.exists()
    assert repr(asset.read_text()) in ko_kernel
    spec = assemble.LANG_SPECS["ko"]
    assert spec.embedded_assets == ("assets/ko/ko_tokenizer.json",)
    assert "assets/ko/ko_tokenizer.json" in _embedded_file_keys(ko_kernel)
    for lang in ("es", "fr", "de"):
        assert assemble.LANG_SPECS[lang].embedded_assets == ()
        assert "assets/ko/ko_tokenizer.json" not in _embedded_file_keys(
            assemble.kernel_source(lang))


def test_ko_kernel_attaches_the_harvested_shard():
    """The ko train kernel prefers the shard-build-ko kernel's attached
    output (kernel_sources) and falls back to the in-kernel build; es/fr/de
    keep the direct build_shard() call and carry no kernel sources."""
    ko_kernel = assemble.kernel_source("ko")
    assert "def acquire_shard" in ko_kernel
    assert "def _attached_shard_valid" in ko_kernel
    assert 'SHARD_KERNEL_SLUG = "tiny-tts-shard-build-ko"' in ko_kernel
    assert "    acquire_shard()" in ko_kernel
    assert 'mark("shard_source", source="attached-kernel-output"' in ko_kernel
    assert 'mark("shard_source", source="in-kernel-build"' in ko_kernel
    meta = assemble.metadata_dict("ko")
    assert meta["kernel_sources"] == ["joqsocjoq/tiny-tts-shard-build-ko"]
    for lang in ("es", "fr", "de"):
        kernel = assemble.kernel_source(lang)
        assert "acquire_shard" not in kernel
        assert "_attached_shard_valid" not in kernel
        assert "    build_shard()" in kernel
        assert assemble.metadata_dict(lang)["kernel_sources"] == []


def _attached_shard_valid_fn(kernel: str):
    """Exec the rendered _attached_shard_valid out of a ko kernel."""
    tree = ast.parse(kernel)
    function = next(n for n in tree.body
                    if isinstance(n, ast.FunctionDef)
                    and n.name == "_attached_shard_valid")
    namespace = {"json": json, "Path": Path}
    exec(compile(ast.Module([function], []), "kernel", "exec"), namespace)
    return namespace["_attached_shard_valid"]


def _fake_shard(tmp_path: Path, rows: int, clips: int | None = None) -> Path:
    """A shard dir shaped like the kernel input: clips/ + manifest rows."""
    shard = tmp_path / "shard"
    (shard / "clips").mkdir(parents=True)
    clips = rows if clips is None else clips
    lines = []
    for i in range(rows):
        name = f"clips/{i:05d}.flac"
        if i < clips:
            (shard / name).write_bytes(b"fLaC")
        lines.append(json.dumps({"path": name, "duration": 5.0,
                                 "transcript": "안녕"}))
    (shard / "shard_manifest.jsonl").write_text("\n".join(lines) + "\n")
    return shard


def test_attached_shard_validation_gate(tmp_path):
    """The attach path accepts only a complete shard: exactly the kernel's
    clip limit, schema-valid rows, every clip on disk. Anything else falls
    back to the in-kernel build (never a short shard)."""
    valid = _attached_shard_valid_fn(assemble.kernel_source("ko"))
    ok, detail = valid(_fake_shard(tmp_path / "ok", 320))
    assert ok, detail
    # One row short of the clip limit: rejected.
    ok, detail = valid(_fake_shard(tmp_path / "short", 319))
    assert not ok and "319 rows" in detail
    # A manifest row whose clip never uploaded: rejected.
    ok, detail = valid(_fake_shard(tmp_path / "missing", 320, clips=319))
    assert not ok and "clip missing" in detail
    # Schema violations: empty transcript, bad duration, unreadable manifest.
    shard = _fake_shard(tmp_path / "schema", 320)
    rows = [json.loads(l) for l in
            (shard / "shard_manifest.jsonl").read_text().splitlines()]
    rows[0]["transcript"] = "  "
    (shard / "shard_manifest.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n")
    ok, detail = valid(shard)
    assert not ok and "empty transcript" in detail
    (shard / "shard_manifest.jsonl").write_text("not json\n")
    ok, detail = valid(shard)
    assert not ok and "unreadable" in detail


def test_attached_shard_found_under_unexpected_mount_layout(tmp_path):
    """A nested mount (not /kaggle/input/<slug>/) is still discovered."""
    tree = ast.parse(assemble.kernel_source("ko"))
    function = next(n for n in tree.body
                    if isinstance(n, ast.FunctionDef)
                    and n.name == "_attached_shard_candidates")
    nested = _fake_shard(tmp_path / "notebooks" / "owner" / "slug", 1)
    namespace = {"Path": Path, "ATTACHED_INPUT_ROOT": tmp_path,
                 "ATTACHED_SHARD_CANDIDATES": (tmp_path / "absent",)}
    exec(compile(ast.Module([function], []), "kernel", "exec"), namespace)
    assert namespace["_attached_shard_candidates"]() == [nested]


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


# ---------------------------------------------------------------------------
# Scale-up variant (es/fr/de)
# ---------------------------------------------------------------------------

SCALEUP_LANGS = ("es", "fr", "de")

# Mean clip duration of the measured proof shards, in seconds, from the
# committed manifests (ops/kaggle/shard_kernel/out-es-v2, out-fr, out-de).
MEAN_DURATION_S = {"es": 11.00, "fr": 11.03, "de": 10.99}


@pytest.mark.parametrize("lang", LANGS)
def test_proof_variant_keeps_the_proof_shape(lang):
    """The proof kernel stays the one the readout measured: 320 clips,
    3000 steps, 9 h of training budget."""
    kernel = assemble.kernel_source(lang, "proof")
    variant = assemble.variant_for(lang, "proof")
    assert variant.clip_count == 320
    assert "limit=320," in kernel
    assert '"--steps", "3000"' in kernel
    assert 'TRAIN_MAX_SECONDS = "32400"' in kernel
    assert '"max_steps": 3000,' in kernel


@pytest.mark.parametrize("lang", SCALEUP_LANGS)
def test_scaleup_variant_scales_the_shard_and_the_training(lang):
    kernel = assemble.kernel_source(lang, "scaleup")
    variant = assemble.variant_for(lang, "scaleup")
    assert variant.clip_count == assemble.LANG_SPECS[lang].scaleup_clip_count
    assert variant.clip_count > 320
    assert f"limit={variant.clip_count}," in kernel
    assert f'"--steps", "{variant.train_steps}"' in kernel
    assert f'"max_steps": {variant.train_steps},' in kernel
    assert f'TRAIN_MAX_SECONDS = "{variant.train_max_seconds}"' in kernel
    # The completeness thresholds follow the shard (98% of it).
    assert f"if converted < {variant.min_clips}:" in kernel
    assert f"if rows < {variant.min_clips}:" in kernel
    assert f"rows of {variant.clip_count}" in kernel


@pytest.mark.parametrize("lang", SCALEUP_LANGS)
def test_scaleup_shard_holds_twenty_to_forty_hours_of_audio(lang):
    """The scale-up target, measured against the proof shards' mean clip
    duration: a scale-up shard is 20-40 h of speech, not the proof's 1 h."""
    variant = assemble.variant_for(lang, "scaleup")
    hours = variant.clip_count * MEAN_DURATION_S[lang] / 3600
    assert 20.0 <= hours <= 40.0, f"{lang}: {hours:.1f} h"


def test_scaleup_has_its_own_kaggle_kernel():
    """The scale-up must never overwrite the proof kernel on Kaggle."""
    meta = assemble.metadata_dict("es", "scaleup")
    proof = assemble.metadata_dict("es", "proof")
    assert meta["id"] == "joqsocjoq/tiny-tts-es-train-scaleup"
    assert proof["id"] == "joqsocjoq/tiny-tts-es-train"
    assert meta["id"] != proof["id"]
    for lang in SCALEUP_LANGS:
        assert assemble.metadata_dict(lang, "scaleup")["id"] == (
            f"joqsocjoq/tiny-tts-{lang}-train-scaleup")


def test_the_shard_builder_follows_the_corpus_policy():
    """The kernel asks the embedded shardprep which builder to use, so the
    policy (corpus size vs the 21 GB kernel disk) is the single decision
    point: German's 29 GB tarball is streamed, es/fr are staged."""
    from training.shardprep import get_spec, should_use_reservoir

    assert should_use_reservoir(get_spec("mls", "de")) is True
    assert should_use_reservoir(get_spec("mls", "es")) is False
    assert should_use_reservoir(get_spec("mls", "fr")) is False
    for lang in ("es", "fr", "de"):
        kernel = assemble.kernel_source(lang, "scaleup")
        assert "should_use_reservoir(spec)" in kernel
        assert "build_shard_reservoir" in kernel
        assert "build_shard_streaming" in kernel


def test_ko_has_no_scaleup_variant():
    """Korean is out of scope for the scale-up."""
    with pytest.raises(ValueError):
        assemble.variant_for("ko", "scaleup")


def test_scaleup_publishes_the_shard_provenance():
    """The shard's provenance sidecar travels with the run, so the shard's
    corpus, license, seed and balance numbers are collectable."""
    kernel = assemble.kernel_source("de", "scaleup")
    assert "shard_manifest.provenance.json" in kernel
    assert '"shard_clip_count": 8000,' in kernel


@pytest.mark.parametrize("lang", SCALEUP_LANGS)
def test_scaleup_build_directory_is_fresh(lang, tmp_path):
    """Same freshness invariant as the proof build: the pushed artifact is
    build-scaleup/, so it must byte-match a fresh assembly."""
    assemble.assemble(lang, tmp_path, "scaleup")
    current = (assemble.build_dir_for(lang, "scaleup") / "kernel.py").read_text()
    regenerated = (tmp_path / "kernel.py").read_text()
    assert current == regenerated, (
        f"ops/kaggle/{lang}_train/build-scaleup/kernel.py is stale: regenerate "
        f"with python ops/kaggle/es_train/assemble.py {lang} --variant scaleup "
        "and commit the result"
    )

