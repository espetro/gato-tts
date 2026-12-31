"""Tests for the training pilot: dtype policy, checkpoint atomicity, plumbing.

The CPU smoke runs here satisfy the Apple Silicon policy: tiny model,
seconds per run. These tests require the CPU-only torch in the project
venv; CUDA behavior is covered by the same code paths on the venue and
is unverified until the first GPU run.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

from training import checkpoint as ckpt
from training import pilot
from training.dtypesel import select_dtype
from training.tinymodel import (
    SyntheticSampler,
    TinyFlowModel,
    tiny_cpu_config,
)

REPO_ROOT = Path(__file__).resolve().parents[2]


# --- dtype selection (pure logic, no torch device needed) ---

def test_dtype_bf16_on_ampere_and_newer():
    for cc in [(8, 0), (8, 6), (9, 0), (10, 0), (12, 0)]:
        choice = select_dtype("cuda", cc)
        assert choice.name == "bf16", cc
        assert not choice.use_grad_scaler, cc


def test_dtype_fp16_with_scaler_on_turing_t4():
    choice = select_dtype("cuda", (7, 5))
    assert choice.name == "fp16"
    assert choice.use_grad_scaler
    assert "Turing" in choice.reason


def test_dtype_fp16_with_scaler_on_older():
    choice = select_dtype("cuda", (6, 1))
    assert choice.name == "fp16"
    assert choice.use_grad_scaler


def test_dtype_cpu_is_fp32_no_scaler():
    choice = select_dtype("cpu")
    assert choice.name == "fp32"
    assert not choice.use_grad_scaler


def test_dtype_cuda_requires_capability():
    with pytest.raises(ValueError):
        select_dtype("cuda")


def test_dtype_rejects_invalid_capability():
    with pytest.raises(ValueError):
        select_dtype("cuda", (-1, 0))


def test_dtype_rejects_unknown_device():
    with pytest.raises(ValueError):
        select_dtype("tpu")


# --- MPS policy ---

def test_dtype_mps_is_fp32_no_scaler():
    """The verified-by-measurement default: fp32 on MPS.

    Measured 2026-12-28 on the real Kitten Pico decoder, forward and backward
    at batch 16 and stretch 64: fp32 1188.3 ms against bf16 1408.0 ms, so bf16
    is 0.84x. MPS has no native bf16 convolution kernel at useful widths and
    this model is convolution-dominated, so a blanket autocast is a net loss.
    The reason string must say so, so the policy is not re-litigated from the
    earlier toy-Linear probe.
    """
    choice = select_dtype("mps")
    assert choice.name == "fp32"
    assert not choice.use_grad_scaler
    assert choice.device_type == "mps"
    assert "0.84x" in choice.reason
    assert "convolution" in choice.reason


def test_dtype_override_bf16_on_mps():
    from training.dtypesel import dtype_override

    choice = dtype_override("mps", "bf16")
    assert choice.name == "bf16"
    assert choice.torch_dtype == "bfloat16"
    assert not choice.use_grad_scaler  # bf16 never scales


def test_dtype_override_fp16_scales_on_cuda_and_mps():
    from training.dtypesel import dtype_override

    # torch.amp.GradScaler is device-generic since torch 2.3; verified working
    # end-to-end on MPS in torch 2.9.1 (scale/unscale/step cycle, 2026-12-25).
    # fp16 without a scaler risks gradient underflow, so both accelerators scale.
    assert dtype_override("cuda", "fp16").use_grad_scaler
    assert dtype_override("mps", "fp16").use_grad_scaler
    assert not dtype_override("cpu", "fp16").use_grad_scaler


def test_dtype_override_rejects_unknown():
    from training.dtypesel import dtype_override

    with pytest.raises(ValueError):
        dtype_override("mps", "int8")


# --- device resolution (pure logic) ---

def test_resolve_device_auto_priority():
    assert pilot.resolve_device("auto", cuda_available=True, mps_available=True) == "cuda"
    assert pilot.resolve_device("auto", cuda_available=False, mps_available=True) == "mps"
    assert pilot.resolve_device("auto", cuda_available=False, mps_available=False) == "cpu"
    assert pilot.resolve_device("auto", cuda_available=True, mps_available=False) == "cuda"


def test_resolve_device_explicit():
    assert pilot.resolve_device("cpu", False, False) == "cpu"
    assert pilot.resolve_device("cuda", True, False) == "cuda"
    assert pilot.resolve_device("mps", False, True) == "mps"


def test_resolve_device_explicit_missing_fails_loud():
    with pytest.raises(RuntimeError, match="cuda"):
        pilot.resolve_device("cuda", cuda_available=False, mps_available=True)
    with pytest.raises(RuntimeError, match="mps"):
        pilot.resolve_device("mps", cuda_available=True, mps_available=False)


def test_dtype_selection_never_uses_is_bf16_supported():
    """Guard the documented rule: capability tuple decides, not torch's
    support probe (wrong answer on T4, where bf16 works but is slow)."""
    import torch

    source = Path(pilot.__file__).read_text()
    assert "is_bf16_supported" not in source
    assert "get_device_capability" in source
    assert not torch.cuda.is_available() or True  # probe exists; result irrelevant


# --- checkpoint atomicity ---

def _tiny_payload(step: int) -> dict:
    import torch

    model = TinyFlowModel(tiny_cpu_config())
    return {
        "step": step,
        "model": model.state_dict(),
        "optimizer": {"fake": step},
        "scaler": None,
        "rng": {"torch": torch.get_rng_state().clone()},
        "sampler": {"index": step, "seed": 0, "generator": b"x"},
        "config_hash": "abc",
        "git_revision": "test",
        "dtype": "fp32",
    }


def test_checkpoint_atomic_write_and_roundtrip(tmp_path):
    import torch

    payload = _tiny_payload(10)
    path, write_s = ckpt.save_checkpoint(tmp_path, 10, payload)
    assert write_s >= 0
    assert path.exists()
    assert not list(tmp_path.glob("*.tmp")), "no tmp files left behind"
    loaded = ckpt.load_checkpoint(path)
    assert loaded["step"] == 10
    for key, tensor in payload["model"].items():
        assert torch.equal(tensor, loaded["model"][key]), key


def test_checkpoint_keeps_only_last_two(tmp_path):
    for step in (25, 50, 75, 100):
        ckpt.save_checkpoint(tmp_path, step, _tiny_payload(step), keep=2)
    remaining = sorted(p.name for p in tmp_path.glob("ckpt_step_*.pt"))
    assert remaining == ["ckpt_step_00000075.pt", "ckpt_step_00000100.pt"]
    assert ckpt.latest_checkpoint(tmp_path).name == "ckpt_step_00000100.pt"


def test_checkpoint_tmp_file_replaced_not_copied(tmp_path):
    """Simulate a crash: a stale tmp file must never be picked up."""
    stale = tmp_path / ".ckpt_step_00000010.pt.9999.tmp"
    stale.write_bytes(b"garbage")
    path, _ = ckpt.save_checkpoint(tmp_path, 10, _tiny_payload(10))
    assert ckpt.latest_checkpoint(tmp_path) == path
    loaded = ckpt.load_checkpoint(path)
    assert loaded["step"] == 10


def test_latest_checkpoint_empty_dir(tmp_path):
    assert ckpt.latest_checkpoint(tmp_path) is None
    assert ckpt.latest_checkpoint(tmp_path / "nonexistent") is None


def test_checkpoint_missing_keys_rejected(tmp_path):
    import torch

    bad = tmp_path / "bad.pt"
    torch.save({"step": 1}, bad)
    with pytest.raises(ValueError, match="missing keys"):
        ckpt.load_checkpoint(bad)


# --- sampler determinism / resumability ---

def test_sampler_resume_reproduces_stream():
    first = SyntheticSampler(4, 16, 8, 32, seed=7)
    for _ in range(3):
        first.next_batch()
    state = first.state_dict()
    expected = first.next_batch()

    second = SyntheticSampler(4, 16, 8, 32, seed=7)
    second.load_state_dict(state)
    batch_next = second.next_batch()
    import torch

    for got, want in zip(batch_next, expected):
        assert torch.equal(got.cpu(), want.cpu())


# --- end-to-end CPU smoke through the real CLI entrypoint ---

def _run_pilot(argv: list[str]) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, "-m", "training.pilot", *argv],
    # NOTE: CPU smoke invocations below pass --device cpu explicitly so the
    # tests are host-independent: on Apple Silicon auto resolves to mps.
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        timeout=300,
    )


def test_cpu_smoke_end_to_end(tmp_path):
    artifact = tmp_path / "out"
    proc = _run_pilot([
        "--steps", "10", "--device", "cpu", "--allow-cpu", "--ckpt-every", "5",
        "--artifact-dir", str(artifact), "--batch-size", "4",
    ])
    assert proc.returncode == 0, proc.stderr
    log_lines = [
        json.loads(line) for line in (artifact / "train_log.jsonl").read_text().splitlines()
    ]
    steps = [r for r in log_lines if r["event"] == "step"]
    assert len(steps) == 10
    for record in steps:
        assert {"step", "loss", "s_per_step", "peak_vram_mb", "rows_per_s"} <= set(record)
    checkpoints = [r for r in log_lines if r["event"] == "checkpoint"]
    assert {c["step"] for c in checkpoints} == {5, 10}
    report = json.loads((artifact / "pilot_report.json").read_text())
    assert report["steps_completed"] == 10
    assert report["drill"] is None
    assert report["environment"]["cuda_available"] is False


def test_gpu_assertion_hard_fails_on_cpu_without_flag(tmp_path):
    if pilot.probe_environment()["cuda_available"]:
        pytest.skip("only meaningful on a machine without CUDA")
    proc = _run_pilot(["--steps", "2", "--device", "cpu", "--artifact-dir", str(tmp_path / "out")])
    assert proc.returncode == pilot.EXIT_ENV
    assert "accelerator assertion failed" in proc.stderr


def test_kill_resume_drill_on_cpu(tmp_path):
    artifact = tmp_path / "out"
    proc = _run_pilot([
        "--steps", "10", "--device", "cpu", "--allow-cpu", "--ckpt-every", "5",
        "--kill-resume-drill", "--artifact-dir", str(artifact),
        "--batch-size", "4",
    ])
    assert proc.returncode == 0, proc.stderr
    report = json.loads((artifact / "pilot_report.json").read_text())
    drill = report["drill"]
    assert drill["kill_step"] == 4
    assert drill["resumed_from_step"] == 4
    continuity = drill["continuity"]
    assert continuity["step_match"]
    assert continuity["params_match"], "resumed params must match pre-kill bitwise on CPU"
    assert continuity["rng_match"]
    assert continuity["position_match"]
    assert continuity["all_match"]
    log_lines = [
        json.loads(line) for line in (artifact / "train_log.jsonl").read_text().splitlines()
    ]
    assert any(r["event"] == "kill" for r in log_lines)
    assert any(r["event"] == "resume" and r["step"] == 4 for r in log_lines)


def test_dry_run_prints_plan_without_training(tmp_path):
    artifact = tmp_path / "out"
    proc = _run_pilot(["--steps", "100", "--device", "cpu", "--kill-resume-drill",
                       "--artifact-dir", str(artifact), "--dry-run"])
    assert proc.returncode == 0, proc.stderr
    plan = json.loads(proc.stdout)
    assert plan["command"] == "python -m training.pilot --steps 100 --kill-resume-drill"
    assert plan["kill_step"] == 40
    assert plan["gpu_assertion_would_pass"] is False  # this Mac has no GPU
    assert not (artifact / "train_log.jsonl").exists(), "dry-run must not train"


def test_wall_clock_budget_exit_code(tmp_path):
    artifact = tmp_path / "out"
    proc = _run_pilot([
        "--steps", "1000", "--device", "cpu", "--allow-cpu", "--artifact-dir", str(artifact),
        "--batch-size", "4", "--max-seconds", "0.001",
    ])
    assert proc.returncode == pilot.EXIT_BUDGET
    assert ckpt.latest_checkpoint(artifact / "checkpoints") is not None


def test_memory_restart_only_when_the_metal_driver_is_over_the_limit(monkeypatch):
    from types import SimpleNamespace

    from training import pilot

    mps, cpu = SimpleNamespace(type="mps"), SimpleNamespace(type="cpu")
    monkeypatch.setattr(pilot, "_mps_driver_gb", lambda: 13.0)
    assert pilot._memory_restart_due(12.0, mps, 100)
    assert not pilot._memory_restart_due(14.0, mps, 100)
    assert not pilot._memory_restart_due(None, mps, 100)
    assert not pilot._memory_restart_due(12.0, cpu, 100)
    assert not pilot._memory_restart_due(12.0, mps, 5)  # never a restart loop


def test_reexec_does_not_leak_open_files(tmp_path):
    """Metal opens its caches without close-on-exec. Job 701 died on 2026-12-26
    after 41 restarts, when the leftovers reached the 256 open-file limit."""
    import subprocess
    import sys
    from pathlib import Path

    script = tmp_path / "leak.py"
    script.write_text(
        "import os, sys\n"
        "from training import pilot\n"
        "fd = os.open(os.devnull, os.O_RDONLY)\n"
        "os.set_inheritable(fd, True)\n"
        "check = f'import os\\ntry:\\n os.fstat({fd}); print(\"leaked\")\\n'\n"
        "check += 'except OSError:\\n print(\"closed\")\\n'\n"
        "real = os.execv\n"
        "os.execv = lambda exe, argv: real(exe, [exe, '-c', check])\n"
        "pilot._reexec()\n"
    )
    repo = Path(__file__).resolve().parents[2]
    out = subprocess.run([sys.executable, str(script)], capture_output=True, text=True,
                         env={"PYTHONPATH": str(repo), "PATH": "/usr/bin:/bin"}, timeout=120)
    assert out.stdout.strip() == "closed", out.stdout + out.stderr
