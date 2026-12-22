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
    assert backend.position() == {"batches_consumed": 3}
    fresh = pocket.PocketBackend(
        model=None, mimi=None, optimizer=None,
        loader_iter=iter(range(100)), device=None, dtype_choice=None,
        scaler=None, args=None, config=None,
    )
    fresh.restore_position({"batches_consumed": 3})
    assert fresh.batches_consumed == 3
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
