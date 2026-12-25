"""Tests for training/pocket.py: fork validation, path resolution, arg wiring.

The real fork import and GPU training are integration concerns (kernel-side);
here the glue's decisions are tested with a synthetic checkout and fake
modules, plus the real cached fork when present.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

from training import pocket


def _fake_checkout(tmp_path: Path, with_git: bool = True) -> Path:
    (tmp_path / "training" / "modules").mkdir(parents=True)
    (tmp_path / "training" / "modules" / "builders.py").write_text("# fake\n")
    (tmp_path / "LICENSE").write_text(pocket.MIT_LICENSE_MARKER + "\n")
    if with_git:
        (tmp_path / ".git").mkdir()
    return tmp_path


def test_resolve_fork_env_over_default(monkeypatch, tmp_path):
    monkeypatch.delenv(pocket.FORK_PATH_ENV, raising=False)
    assert pocket.resolve_fork() == pocket.DEFAULT_FORK_CACHE
    fake = tmp_path / "fork"
    monkeypatch.setenv(pocket.FORK_PATH_ENV, str(fake))
    assert pocket.resolve_fork() == fake
    assert pocket.resolve_fork(tmp_path / "explicit") == tmp_path / "explicit"


def test_validate_fork_rejects_wrong_shape(tmp_path):
    with pytest.raises(pocket.ForkError, match="does not look like"):
        pocket.validate_fork(tmp_path / "empty")


def test_validate_fork_rejects_unpinned_rev(tmp_path):
    checkout = _fake_checkout(tmp_path / "fork")
    real_git = pytest.importorskip("shutil").which("git")
    if not real_git:
        pytest.skip("git not available")
    import subprocess

    subprocess.run(["git", "init", "-q"], cwd=checkout, check=True)
    subprocess.run(["git", "config", "core.hooksPath", "/dev/null"],
                   cwd=checkout, check=True)
    subprocess.run(["git", "-c", "user.email=t@t", "-c", "user.name=t",
                    "commit", "-q", "--no-verify", "--allow-empty", "-m", "x"],
                   cwd=checkout, check=True)
    with pytest.raises(pocket.ForkError, match="pinned fork"):
        pocket.validate_fork(checkout)


def test_validate_fork_accepts_shape_without_git(tmp_path):
    checkout = _fake_checkout(tmp_path / "fork", with_git=False)
    assert pocket.validate_fork(checkout) == pocket.FORK_PIN[:12]


def test_validate_fork_rejects_wrong_license(tmp_path):
    checkout = _fake_checkout(tmp_path / "fork", with_git=False)
    (checkout / "LICENSE").write_text("GPL all the things\n")
    with pytest.raises(pocket.ForkError, match="MIT"):
        pocket.validate_fork(checkout)


def _overlay_dir(tmp_path: Path) -> Path:
    """Cached pinned fork + our training modules, the venue package layout."""
    fork = pocket.DEFAULT_FORK_CACHE
    if not (fork / "training" / "args.py").exists():
        pytest.skip("pinned fork cache not cloned on this machine")
    overlay = tmp_path / "overlay"
    import shutil

    shutil.copytree(fork / "training", overlay / "training")
    shutil.copytree(fork / "pocket_tts", overlay / "pocket_tts")
    shutil.copy2(fork / "LICENSE", overlay / "LICENSE")
    for module in ("__init__.py", "pilot.py", "pocket.py", "dtypesel.py",
                   "checkpoint.py", "tinymodel.py", "shardprep.py"):
        (overlay / "training" / module).write_text(
            (Path(pocket.__file__).parent / module).read_text()
        )
    # Non-module assets ride the same overlay path on the kernel
    # (EMBEDDED_FILES -> <fork>/training/<path>).
    assets = Path(pocket.__file__).parent / "assets"
    if assets.exists():
        shutil.copytree(assets, overlay / "training" / "assets")
    return overlay


def test_build_train_args_uses_upstream_dataclasses(tmp_path):
    """TrainArgs wiring against the real fork dataclasses, in a fresh process
    (the fork owns the `training` package name; an overlay subprocess is the
    honest venue layout)."""
    overlay = _overlay_dir(tmp_path)
    code = (
        "import sys; sys.path.insert(0, %r);"
        "import training.pocket as glue;"
        "modules = glue.load_fork_modules(glue.resolve_fork(%r));"
        "args = glue.build_train_args(modules, '/tmp/shard_manifest.jsonl',"
        " steps=100, batch_size=8, lr=2e-4, seed=7);"
        "assert args.model_config == 'pocket_tts/config/english.yaml';"
        "assert args.batch_size == 8 and args.max_steps == 100;"
        "assert args.data.train_jsonl == '/tmp/shard_manifest.jsonl';"
        "assert args.optim.type == 'adamw';"
        "assert args.start_from_pretrained is False;"
        "assert args.compile is False;"
        "print('train args wiring ok')"
    ) % (str(overlay), str(overlay))
    import subprocess

    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, timeout=300,
    )
    assert result.returncode == 0, result.stderr
    assert "train args wiring ok" in result.stdout


def test_pocket_backend_position_roundtrip_with_fake_loader():
    """position()/restore_position() replay semantics without any torch I/O."""
    backend = pocket.PocketBackend(
        model=None, mimi=None, optimizer=None,
        loader_iter=iter(range(100)), device=None, dtype_choice=None,
        scaler=None, args=None, config=None,
    )
    backend.batches_consumed = 3
    backend.steps_done = 1
    assert backend.position() == {"batches_consumed": 3, "steps_done": 1}
    fresh = pocket.PocketBackend(
        model=None, mimi=None, optimizer=None,
        loader_iter=iter(range(100)), device=None, dtype_choice=None,
        scaler=None, args=None, config=None,
    )
    fresh.restore_position({"batches_consumed": 3, "steps_done": 1})
    assert fresh.batches_consumed == 3
    assert fresh.steps_done == 1, "the LR schedule must resume, not restart warmup"
    assert next(fresh.loader_iter) == 3, "replay must continue the exact stream"


def test_overlay_import_time_correctness(tmp_path):
    """The assembled venue layout must import training.pilot cleanly.

    Overlay = cached pinned fork + our training modules in its package. This
    is the import the Kaggle kernel performs; it needs the fork's runtime
    deps but no GPU, no model weights, no network.
    """
    overlay = _overlay_dir(tmp_path)
    code = (
        "import sys; sys.path.insert(0, %r);"
        "import training.pilot, training.pocket, training.shardprep;"
        "print('overlay import ok')"
    ) % str(overlay)
    import subprocess

    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, timeout=300,
    )
    assert result.returncode == 0, result.stderr
    assert "overlay import ok" in result.stdout


def test_build_es_finetune_args_uses_upstream_dataclasses(tmp_path):
    """The section-7 TrainArgs deltas, asserted against the real fork
    dataclasses in the venue overlay layout (subprocess, like the pilot
    wiring test). Every value is cited in build_es_finetune_args' comments."""
    overlay = _overlay_dir(tmp_path)
    code = (
        "import sys; sys.path.insert(0, %r);"
        "import training.pocket as glue;"
        "modules = glue.load_fork_modules(glue.resolve_fork(%r));"
        "args = glue.build_es_finetune_args(modules, '/tmp/shard_manifest.jsonl',"
        " sample_sentences=['Una frase.', 'Dos frases.', 'Tres.'],"
        " run_dir='/tmp/esrun', steps=3000, batch_size=8, grad_accum_steps=8, seed=0);"
        "assert args.model_config == 'pocket_tts/config/spanish.yaml';"
        "assert args.start_from_pretrained is True;"
        "assert args.reset_text_embedding is False;"
        "assert args.model_overrides == {};"
        "assert args.data.train_jsonl == '/tmp/shard_manifest.jsonl';"
        "assert args.data.valid_jsonl == '/tmp/shard_manifest.jsonl';"
        "assert args.data.max_duration_sec == 12.0;"
        "assert args.data.max_voice_prompt_sec == 5.0;"
        "assert args.data.precompute is True;"
        "assert args.flow.type == 'lsd' and args.flow.kwargs == {};"
        "assert args.optim.type == 'muon';"
        "assert args.optim.lr == 2e-5 and args.optim.muon_lr == 5e-4;"
        "assert args.optim.schedule == 'constant';"
        "assert args.optim.warmup_steps == 100;"
        "assert args.batch_size == 8 and args.grad_accum_steps == 8;"
        "assert args.max_steps == 3000 and args.seed == 0;"
        "assert args.flow_batch_multiplier == 4;"
        "assert args.eos_loss_weight == 0.1;"
        "assert args.text_dropout == 0.2 and args.voice_dropout == 0.2;"
        "assert args.stats_ema_steps == 0;"
        "assert args.ema_decay == 0.999;"
        "assert args.compile is False;"
        "assert args.sample_sentences == ['Una frase.', 'Dos frases.', 'Tres.'];"
        "assert args.sample_freq == 500;"
        "assert args.ckpt_freq == 500 and args.num_ckpt_keep == 3;"
        "assert str(args.run_dir) == '/tmp/esrun';"
        "print('es finetune args wiring ok')"
    ) % (str(overlay), str(overlay))
    import subprocess

    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, timeout=300,
    )
    assert result.returncode == 0, result.stderr
    assert "es finetune args wiring ok" in result.stdout


def test_build_ko_finetune_args_uses_upstream_dataclasses(tmp_path):
    """The ko preset is the cross-language recipe (upstream
    finetune_language.yaml shape), pinned against the real fork dataclasses
    in the venue overlay — mirroring the es/fr/de wiring tests. The override
    path must resolve inside the overlay exactly as it does in the kernel."""
    overlay = _overlay_dir(tmp_path)
    code = (
        "import sys; sys.path.insert(0, %r);"
        "import training.pocket as glue;"
        "modules = glue.load_fork_modules(glue.resolve_fork(%r));"
        "args = glue.build_ko_finetune_args(modules, '/tmp/shard_manifest.jsonl',"
        " sample_sentences=['한국어 문장.'],"
        " run_dir='/tmp/korun', steps=3000, batch_size=8, grad_accum_steps=8, seed=0);"
        "assert args.model_config == 'pocket_tts/config/english.yaml';"
        "assert args.start_from_pretrained is True;"
        "assert args.reset_text_embedding is True;"
        "ov = args.model_overrides['flow_lm.lookup_table.tokenizer_path'];"
        "assert ov.endswith('training/assets/ko/ko_tokenizer.json'), ov;"
        "import os; assert os.path.exists(ov), ov;"
        "assert args.data.train_jsonl == '/tmp/shard_manifest.jsonl';"
        "assert args.data.max_duration_sec == 12.0;"
        "assert args.flow.type == 'lsd' and args.flow.kwargs == {};"
        "assert args.optim.type == 'muon';"
        "assert args.optim.lr == 2e-4;"
        "assert args.optim.schedule == 'constant';"
        "assert args.optim.warmup_steps == 100;"
        "assert args.batch_size == 8 and args.grad_accum_steps == 8;"
        "assert args.max_steps == 3000 and args.seed == 0;"
        "assert args.flow_batch_multiplier == 4;"
        "assert args.eos_loss_weight == 0.1;"
        "assert args.text_dropout == 0.2 and args.voice_dropout == 0.2;"
        "assert args.stats_ema_steps == 1000;"
        "assert args.ema_decay == 0.999;"
        "assert args.compile is False;"
        "assert args.sample_freq == 500;"
        "assert args.ckpt_freq == 500 and args.num_ckpt_keep == 3;"
        # The dotted override must land on the donor config's lookup table:
        # english.yaml already says tokenizer: tokenizers and n_bins 4000 ==
        # the ko vocab, so only the path changes (builders.py:31-51).
        "cfg = modules.builders.load_model_config("
        " str(__import__('pathlib').Path(%r) / args.model_config),"
        " args.model_overrides);"
        "lt = cfg.flow_lm.lookup_table;"
        "assert lt.tokenizer == 'tokenizers';"
        "assert lt.n_bins == 4000;"
        "assert lt.tokenizer_path == ov;"
        # Pin the upstream reset mechanism at this pin: warm-start drops
        # conditioner.embed.* and strict-loads the rest (builders.py:199-220).
        "import inspect;"
        "src = inspect.getsource(modules.builders.build_models);"
        "assert 'reset_text_embedding' in src;"
        "assert 'conditioner.embed.' in src;"
        "print('ko finetune args wiring ok')"
    ) % (str(overlay), str(overlay), str(overlay))
    import subprocess

    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, timeout=300,
    )
    assert result.returncode == 0, result.stderr
    assert "ko finetune args wiring ok" in result.stdout


def test_pilot_argv_accepts_ko_finetune():
    from training import pilot

    args = pilot.parse_args([
        "--train-preset", "ko-finetune",
        "--sample-sentences-file", "/tmp/ko_sentences.txt",
    ])
    assert args.train_preset == "ko-finetune"


def test_pilot_preset_keeps_no_ema_and_takes_accum(tmp_path):
    """Measurement shape unchanged: the pilot preset runs without an EMA and
    grad_accum_steps passes through to TrainArgs."""
    overlay = _overlay_dir(tmp_path)
    code = (
        "import sys; sys.path.insert(0, %r);"
        "import training.pocket as glue;"
        "modules = glue.load_fork_modules(glue.resolve_fork(%r));"
        "args = glue.build_train_args(modules, '/tmp/m.jsonl', steps=10,"
        " batch_size=4, lr=1e-4, seed=3, grad_accum_steps=2);"
        "assert args.ema_decay == 0.0;"
        "assert args.grad_accum_steps == 2;"
        "print('pilot preset shape ok')"
    ) % (str(overlay), str(overlay))
    import subprocess

    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, timeout=300,
    )
    assert result.returncode == 0, result.stderr
    assert "pilot preset shape ok" in result.stdout


def test_pilot_argv_new_flags():
    """The es-finetune surface: preset choice, sentences file, accum steps."""
    from training import pilot

    args = pilot.parse_args([
        "--steps", "3000", "--train-preset", "es-finetune",
        "--sample-sentences-file", "/tmp/sentences.txt",
        "--grad-accum-steps", "8", "--ckpt-every", "500", "--keep", "3",
    ])
    assert args.train_preset == "es-finetune"
    assert args.sample_sentences_file == "/tmp/sentences.txt"
    assert args.grad_accum_steps == 8
    assert args.ckpt_every == 500 and args.keep == 3
    default = pilot.parse_args([])
    assert default.train_preset == "pilot"
    assert default.grad_accum_steps == 1
    assert default.sample_sentences_file is None


def test_pocket_backend_interface_covers_pilot_calls():
    """Regression for the es-train v2 step-500 crash: pilot.py calls methods on
    the backend object that the tiny backend has but PocketBackend lacked
    (config_summary). CPU smoke never exercised the pocket path, so pin the
    interface statically: every method pilot.py invokes on `backend` must be
    defined on PocketBackend.
    """
    import re

    pilot_src = (Path(__file__).parent.parent / "pilot.py").read_text()
    called = sorted(set(re.findall(r"backend\.(\w+)\(", pilot_src)))
    missing = [name for name in called if not callable(getattr(pocket.PocketBackend, name, None))]
    assert not missing, f"PocketBackend missing methods pilot.py calls: {missing}"


def test_build_lang_finetune_args_fr_de_configs(tmp_path):
    """The fr/de presets differ from es only in model_config — same-language
    fine-tunes of the released French/German weights, same recipe."""
    overlay = _overlay_dir(tmp_path)
    code = (
        "import sys; sys.path.insert(0, %r);"
        "import training.pocket as glue;"
        "modules = glue.load_fork_modules(glue.resolve_fork(%r));"
        "fr = glue.build_lang_finetune_args('fr', modules, '/tmp/m.jsonl',"
        " sample_sentences=['Une phrase.'], run_dir='/tmp/frrun');"
        "de = glue.build_lang_finetune_args('de', modules, '/tmp/m.jsonl',"
        " sample_sentences=['Ein Satz.'], run_dir='/tmp/derun');"
        "assert fr.model_config == 'pocket_tts/config/french.yaml';"
        "assert de.model_config == 'pocket_tts/config/german.yaml';"
        "assert fr.start_from_pretrained is True and fr.reset_text_embedding is False;"
        "assert de.optim.lr == 2e-5 and fr.stats_ema_steps == 0;"
        "assert sorted(glue.FINETUNE_LANG_CONFIGS) == ['de', 'es', 'fr'];"
        "print('fr/de finetune args wiring ok')"
    ) % (str(overlay), str(overlay))
    import subprocess

    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, timeout=300,
    )
    assert result.returncode == 0, result.stderr
    assert "fr/de finetune args wiring ok" in result.stdout


def test_synthesize_samples_creates_nested_output_dir():
    """Regression for es-train v3 step-500 crash: upstream write_samples does
    out_dir.mkdir(exist_ok=True) — one level, no parents — so the glue must
    create the nested run_dir itself before delegating."""
    src = (Path(__file__).parent.parent / "pocket.py").read_text()
    synth = src[src.index("def synthesize_samples"):]
    synth = synth[: synth.index("def restore_position")]
    mkdir_pos = synth.index("out_dir.mkdir(parents=True, exist_ok=True)")
    write_pos = synth.index("write_samples(")
    assert mkdir_pos < write_pos, "parent creation must precede the write_samples call"


# --- optimizer contract (docs/research/2026-12-25-optimizer-contract-incident.md) ---


class _ScalarModel:
    """Loss = w * batch value, so the gradient is the batch value itself."""

    def __new__(cls):
        import torch

        class M(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.w = torch.nn.Parameter(torch.tensor(1.0))

            def forward(self, latents, *_a, **_k):
                return self.w * latents, {}

        return M()


def _step_backend(monkeypatch, values, accum, warmup=0, max_norm=1e9):
    """PocketBackend over a scalar model, with the upstream lr_at semantics
    and param groups shaped like upstream's: lr_scale set, lr a wrong default."""
    from types import SimpleNamespace as NS

    import torch

    model = _ScalarModel()
    opt = torch.optim.SGD([{"params": [model.w], "lr_scale": 25.0}], lr=0.02)

    def lr_at(step, args):
        if step < args.optim.warmup_steps:
            return args.optim.lr * (step + 1) / args.optim.warmup_steps
        return args.optim.lr

    backend = pocket.PocketBackend(
        model=model, mimi=None, optimizer=opt,
        loader_iter=iter([NS(value=torch.tensor(float(v)), text_tokens=[]) for v in values]),
        device=torch.device("cpu"), dtype_choice=NS(name="fp32", torch_dtype="float32"),
        scaler=None, config=None, modules=NS(train_utils=NS(lr_at=lr_at)),
        args=NS(grad_accum_steps=accum, batch_size=2, stats_ema_steps=0,
                optim=NS(lr=2e-5, warmup_steps=warmup, max_norm=max_norm)),
    )
    monkeypatch.setattr(pocket.PocketBackend, "modules_encode",
                        lambda self, b: (b.value, None, None, None))
    return backend


def test_step_writes_scheduled_lr_into_every_group(monkeypatch):
    backend = _step_backend(monkeypatch, [1, 1, 1], accum=1, warmup=2)
    seen = []
    for _ in range(3):
        backend.step()
        seen.append(backend.optimizer.param_groups[0]["lr"])
    assert seen == pytest.approx([2.5e-4, 5e-4, 5e-4]), "warmup, then lr * lr_scale"


def test_step_accumulates_the_mean_gradient(monkeypatch):
    backend = _step_backend(monkeypatch, [1, 2, 3, 6], accum=4)
    loss, rows = backend.step()
    assert backend.batches_consumed == 4 and backend.steps_done == 1
    assert rows == 8, "rows = micro-batch x accumulation"
    assert loss == pytest.approx(3.0)
    assert backend.last_metrics["grad_norm"] == pytest.approx(3.0)
    assert backend.model.w.item() == pytest.approx(1.0 - 5e-4 * 3.0)


def test_step_refuses_nonfinite_gradient(monkeypatch):
    backend = _step_backend(monkeypatch, [float("nan")], accum=1)
    with pytest.raises(RuntimeError, match="non-finite"):
        backend.step()
    assert backend.model.w.item() == 1.0, "weights untouched"


def test_student_overrides_keep_the_teacher_interface():
    for shape in pocket.STUDENT_SHAPES:
        o = pocket.student_overrides(shape)
        d = o["flow_lm.transformer.d_model"]
        attn = o.get("flow_lm.transformer.attn_dim", d)
        assert attn // o["flow_lm.transformer.num_heads"] == 64, "teacher head width"
        assert o.get("flow_lm.z_dim", d) == 1024, "frozen heads read the teacher's z"


def test_restore_teacher_heads_overwrites_random_heads():
    from types import SimpleNamespace as NS

    import torch

    def lm():
        return NS(flow_net=torch.nn.Linear(4, 4), out_eos=torch.nn.Linear(4, 1))

    model = NS(distill_teacher=lm(), flow_lm=lm())
    pocket.restore_teacher_heads(model)
    for head in ("flow_net", "out_eos"):
        want = getattr(model.distill_teacher, head).weight
        assert torch.equal(getattr(model.flow_lm, head).weight, want)


def test_phoneme_student_and_spelling_teacher_read_the_same_text():
    """Only the student's tokens are phonemised, and its z fit must see them too."""
    from types import SimpleNamespace

    import torch

    from training.ipa import encode_spanish

    ids = [ord(c) for c in "la casa"]
    tokenizer = SimpleNamespace(decode=lambda t: "".join(map(chr, t)))
    student = SimpleNamespace(conditioner=SimpleNamespace(tokenizer=tokenizer))
    seen = []
    model = SimpleNamespace(
        flow_lm=student,
        backbone_z=lambda module, x, text, *a, **k: seen.append(text[0].tolist()))
    pocket.install_student_text(model, "ipa-es")
    model.backbone_z(student, None, [torch.tensor(ids)])
    model.backbone_z("teacher", None, [torch.tensor(ids)])
    assert seen == [encode_spanish("la casa"), ids]
    with pytest.raises(KeyError):
        pocket.install_student_text(model, "ipa-xx")


def test_overrides_sidecar_names_the_text_frontend(tmp_path):
    import json

    for name, expected in ((None, {"a": 1}), ("ipa-es", {"a": 1, "student_text": "ipa-es"})):
        pocket.write_overrides(tmp_path / "m.safetensors", {"a": 1}, name)
        assert json.loads((tmp_path / "m.overrides.json").read_text()) == expected
