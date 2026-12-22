"""Measured training pilot: ``python -m training.pilot``.

The pilot exists to measure the venue, not to train a model: steps/s,
peak VRAM, data throughput, checkpoint write time, and a kill-and-resume
drill. One module runs unchanged on all three venues:

- Kaggle batch (Save & Run All): a notebook cell runs
  ``!python -m training.pilot ...``
- Colab: the same argv in a cell; artifacts copied off before the kernel idles
- HF Jobs: ``python -m training.pilot ...`` as the container argv

Contract: zero interactive input; config by argv and environment; every
artifact under the directory given by ``PILOT_ARTIFACT_DIR`` (or
``--artifact-dir``); meaningful exit codes:

- 0: completed (or ``--dry-run`` printed the plan)
- 2: GPU assertion failed at step 0 (no CUDA or no nvidia-smi)
- 3: wall-clock budget exhausted (a checkpoint is written before exit)
- 1: any other failure

Single GPU only, no DDP. ``CUDA_VISIBLE_DEVICES`` is honored via torch.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import platform
import random
import shutil
import subprocess
import sys
import time
from dataclasses import asdict
from pathlib import Path

import torch

from training.checkpoint import (
    config_hash,
    latest_checkpoint,
    load_checkpoint,
    save_checkpoint,
)
from training.dtypesel import select_dtype
from training.tinymodel import (
    SyntheticSampler,
    TinyFlowConfig,
    TinyFlowModel,
    flow_loss,
    param_sha256,
    tiny_cpu_config,
)

EXIT_OK = 0
EXIT_ENV = 2
EXIT_BUDGET = 3
EXIT_ERROR = 1

ARTIFACT_ENV_VAR = "PILOT_ARTIFACT_DIR"
LOG_FILE = "train_log.jsonl"
REPORT_FILE = "pilot_report.json"
CHECKPOINT_SUBDIR = "checkpoints"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="python -m training.pilot",
        description="Measured training pilot (module docstring is the venue contract).",
    )
    parser.add_argument("--steps", type=int, default=100, help="total optimizer steps")
    parser.add_argument(
        "--kill-resume-drill",
        action="store_true",
        help="simulate a kill at ~40%% of the run, resume from checkpoint, verify continuity",
    )
    parser.add_argument(
        "--allow-cpu",
        action="store_true",
        help="permit CPU execution for the Apple Silicon smoke ONLY; logged loudly",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="probe the environment, print the resolved plan, train nothing",
    )
    parser.add_argument(
        "--artifact-dir",
        default=os.environ.get(ARTIFACT_ENV_VAR, "pilot_out"),
        help=f"artifact directory (default: ${ARTIFACT_ENV_VAR} or ./pilot_out)",
    )
    parser.add_argument("--ckpt-every", type=int, default=25, help="checkpoint cadence in steps")
    parser.add_argument("--keep", type=int, default=2, help="rolling checkpoints retained")
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument(
        "--max-seconds",
        type=float,
        default=None,
        help="wall-clock budget; on exhaustion a checkpoint is written and exit code is 3",
    )
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--model-width", type=int, default=None, help="override tiny model width")
    parser.add_argument("--model-layers", type=int, default=None, help="override tiny model depth")
    return parser.parse_args(argv)


def probe_environment() -> dict:
    """Everything the GPU assertion and the dtype decision need."""
    cuda_available = torch.cuda.is_available()
    nvidia_smi = shutil.which("nvidia-smi")
    device_count = torch.cuda.device_count() if cuda_available else 0
    compute_capability = None
    device_name = None
    if cuda_available:
        capability = torch.cuda.get_device_capability(0)
        compute_capability = (int(capability[0]), int(capability[1]))
        device_name = torch.cuda.get_device_name(0)
    return {
        "torch_version": torch.__version__,
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "cuda_available": cuda_available,
        "nvidia_smi_present": nvidia_smi is not None,
        "device_count": device_count,
        "device_name": device_name,
        "compute_capability": compute_capability,
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "dtype": asdict(select_dtype(compute_capability)),
    }


def git_revision() -> str:
    """Best-effort git revision of the repo running the pilot."""
    try:
        root = Path(__file__).resolve().parent.parent
        out = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=root, capture_output=True, text=True, timeout=10,
        )
        return out.stdout.strip() if out.returncode == 0 else "unknown"
    except Exception:
        return "unknown"


def _model_config(device: torch.device) -> TinyFlowConfig:
    return tiny_cpu_config() if device.type == "cpu" else TinyFlowConfig()


def _build_model(args: argparse.Namespace, device: torch.device) -> TinyFlowModel:
    config = _model_config(device)
    if args.model_width is not None:
        config.width = args.model_width
    if args.model_layers is not None:
        config.layers = args.model_layers
    return TinyFlowModel(config).to(device)


def _rng_snapshot() -> dict:
    snapshot = {"torch": torch.get_rng_state().clone(), "python": random.getstate(), "numpy": None}
    try:
        import numpy as np

        snapshot["numpy"] = np.random.get_state()
    except ImportError:
        pass
    if torch.cuda.is_available():
        snapshot["cuda"] = torch.cuda.get_rng_state_all()
    return snapshot


def _rng_restore(snapshot: dict) -> None:
    torch.set_rng_state(snapshot["torch"])
    random.setstate(snapshot["python"])
    if snapshot.get("numpy") is not None:
        import numpy as np

        np.random.set_state(snapshot["numpy"])
    if snapshot.get("cuda") is not None:
        torch.cuda.set_rng_state_all(snapshot["cuda"])


def _rng_sha(rng_snapshot: dict) -> str:
    import hashlib

    return hashlib.sha256(rng_snapshot["torch"].numpy().tobytes()).hexdigest()


def _log_line(log_path: Path, record: dict) -> None:
    with open(log_path, "a") as handle:
        handle.write(json.dumps(record) + "\n")


class _BudgetExhausted(Exception):
    def __init__(self, step: int):
        self.step = step


def _payload(args, model, optimizer, scaler, sampler, step, dtype_choice) -> dict:
    return {
        "step": step,
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scaler": scaler.state_dict() if scaler is not None else None,
        "rng": _rng_snapshot(),
        "sampler": sampler.state_dict(),
        "config_hash": config_hash(
            {"steps": args.steps, "seed": args.seed, "batch_size": args.batch_size,
             "lr": args.lr, "width": args.model_width, "layers": args.model_layers}
        ),
        "git_revision": git_revision(),
        "dtype": dtype_choice.name,
    }


def _train_segment(
    args: argparse.Namespace,
    artifact_dir: Path,
    device: torch.device,
    dtype_choice,
    kill_step: int | None,
    log_path: Path,
) -> dict:
    """Train from the newest checkpoint (or from scratch) to args.steps.

    With ``kill_step`` set, returns at that step after writing a
    checkpoint and snapshotting continuity references, simulating a
    process kill. Without it, runs to completion. All training state is
    local to this function so the kill drill tears it down for real.
    """
    config = _model_config(device)
    if args.model_width is not None:
        config.width = args.model_width
    if args.model_layers is not None:
        config.layers = args.model_layers
    model = TinyFlowModel(config).to(device)
    if device.type == "cuda":
        model.to(getattr(torch, dtype_choice.torch_dtype))
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    scaler = (
        torch.cuda.amp.GradScaler()
        if device.type == "cuda" and dtype_choice.use_grad_scaler
        else None
    )

    resumed_from_step = 0
    resume_path = latest_checkpoint(artifact_dir / CHECKPOINT_SUBDIR)
    if resume_path is not None:
        payload = load_checkpoint(resume_path)
        model.load_state_dict(payload["model"])
        optimizer.load_state_dict(payload["optimizer"])
        if scaler is not None and payload.get("scaler") is not None:
            scaler.load_state_dict(payload["scaler"])
        _rng_restore(payload["rng"])
        sampler = SyntheticSampler(
            args.batch_size, config.seq_len, config.latent_dim, config.vocab,
            seed=args.seed, device=device,
        )
        sampler.load_state_dict(payload["sampler"])
        resumed_from_step = payload["step"]
        _log_line(log_path, {"event": "resume", "step": resumed_from_step,
                             "checkpoint": str(resume_path)})
    else:
        sampler = SyntheticSampler(
            args.batch_size, config.seq_len, config.latent_dim, config.vocab,
            seed=args.seed, device=device,
        )

    step_times: list[float] = []
    peak_vram_mb = 0.0
    checkpoint_writes: list[dict] = []
    segment_start = time.perf_counter()
    loss = None

    for step in range(resumed_from_step + 1, args.steps + 1):
        step_start = time.perf_counter()
        tokens, latents, noise, t = sampler.next_batch()
        optimizer.zero_grad(set_to_none=True)
        if scaler is not None:
            with torch.cuda.amp.autocast(dtype=getattr(torch, dtype_choice.torch_dtype)):
                loss = flow_loss(model, tokens, latents, noise, t)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            loss = flow_loss(model, tokens, latents, noise, t)
            loss.backward()
            optimizer.step()
        step_s = time.perf_counter() - step_start
        step_times.append(step_s)
        if device.type == "cuda":
            peak_vram_mb = max(peak_vram_mb, torch.cuda.max_memory_allocated() / 2**20)
            torch.cuda.reset_peak_memory_stats()
        _log_line(log_path, {
            "event": "step", "step": step, "loss": round(loss.item(), 6),
            "s_per_step": round(step_s, 4), "peak_vram_mb": round(peak_vram_mb, 1),
            "rows_per_s": round(args.batch_size / step_s, 1), "sampler_index": sampler.index,
        })

        if kill_step is not None and step == kill_step:
            payload = _payload(args, model, optimizer, scaler, sampler, step, dtype_choice)
            path, write_s = save_checkpoint(
                artifact_dir / CHECKPOINT_SUBDIR, step, payload, keep=args.keep
            )
            _log_line(log_path, {"event": "checkpoint", "step": step, "path": str(path),
                                 "write_s": round(write_s, 4), "reason": "pre-kill drill"})
            return {
                "outcome": "killed",
                "step": step,
                "loss": loss.item(),
                "continuity_snapshot": {
                    "step": step,
                    "param_sha256": param_sha256(model),
                    "rng_sha256": _rng_sha(payload["rng"]),
                    "sampler_index": sampler.index,
                },
                "peak_vram_mb": peak_vram_mb,
                "step_times": step_times,
                "checkpoint_writes": checkpoint_writes,
                "resumed_from_step": resumed_from_step,
            }

        if step % args.ckpt_every == 0 or step == args.steps:
            payload = _payload(args, model, optimizer, scaler, sampler, step, dtype_choice)
            path, write_s = save_checkpoint(
                artifact_dir / CHECKPOINT_SUBDIR, step, payload, keep=args.keep
            )
            checkpoint_writes.append({"step": step, "write_s": write_s, "path": str(path)})
            _log_line(log_path, {"event": "checkpoint", "step": step, "path": str(path),
                                 "write_s": round(write_s, 4), "reason": "cadence"})

        if args.max_seconds is not None and time.perf_counter() - segment_start > args.max_seconds:
            payload = _payload(args, model, optimizer, scaler, sampler, step, dtype_choice)
            save_checkpoint(artifact_dir / CHECKPOINT_SUBDIR, step, payload, keep=args.keep)
            raise _BudgetExhausted(step)

    return {
        "outcome": "completed",
        "step": args.steps,
        "loss": loss.item() if loss is not None else None,
        "peak_vram_mb": peak_vram_mb,
        "step_times": step_times,
        "checkpoint_writes": checkpoint_writes,
        "resumed_from_step": resumed_from_step,
    }


def _verify_resume(args: argparse.Namespace, artifact_dir: Path,
                   snapshot: dict) -> dict:
    """Reload the pre-kill checkpoint from disk and compare against the
    continuity snapshot taken in memory just before the simulated kill.

    Bitwise equality is expected on CPU and on CUDA with deterministic
    settings; any mismatch is reported, not hidden.
    """
    path = (artifact_dir / CHECKPOINT_SUBDIR
            / f"ckpt_step_{snapshot['step']:08d}.pt")
    payload = load_checkpoint(path)
    model = _build_model(args, torch.device("cpu"))
    model.load_state_dict(payload["model"])
    checks = {
        "step_match": payload["step"] == snapshot["step"],
        "params_match": param_sha256(model) == snapshot["param_sha256"],
        "rng_match": _rng_sha(payload["rng"]) == snapshot["rng_sha256"],
        "sampler_index_match": payload["sampler"]["index"] == snapshot["sampler_index"],
    }
    checks["all_match"] = all(checks.values())
    return {"checkpoint": str(path), **checks}


def _summarize(times: list[float], batch_size: int) -> dict:
    if not times:
        return {"median_s_per_step": None, "mean_rows_per_s": None}
    ordered = sorted(times)
    return {
        "median_s_per_step": round(ordered[len(ordered) // 2], 4),
        "mean_rows_per_s": round(batch_size / (sum(times) / len(times)), 1),
    }


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.steps < 1:
        print("error: --steps must be >= 1", file=sys.stderr)
        return EXIT_ERROR
    artifact_dir = Path(args.artifact_dir)
    probe = probe_environment()

    if args.dry_run:
        plan = {
            "command": f"python -m training.pilot --steps {args.steps}"
            + (" --kill-resume-drill" if args.kill_resume_drill else ""),
            "artifact_dir": str(artifact_dir),
            "ckpt_every": args.ckpt_every,
            "keep": args.keep,
            "kill_step": int(args.steps * 0.4) if args.kill_resume_drill else None,
            "gpu_assertion_would_pass": probe["cuda_available"] and probe["nvidia_smi_present"],
            "environment": probe,
        }
        print(json.dumps(plan, indent=2, default=str))
        return EXIT_OK

    artifact_dir.mkdir(parents=True, exist_ok=True)
    log_path = artifact_dir / LOG_FILE
    _log_line(log_path, {"event": "start", "args": vars(args), "environment": probe,
                         "git_revision": git_revision()})

    gpu_ok = probe["cuda_available"] and probe["nvidia_smi_present"]
    if not gpu_ok and not args.allow_cpu:
        _log_line(log_path, {"event": "gpu_assertion_failed", "probe": probe})
        print(
            "FATAL: GPU assertion failed at step 0: "
            f"cuda_available={probe['cuda_available']} "
            f"nvidia_smi_present={probe['nvidia_smi_present']}. "
            "Silent CPU fallback is a documented failure mode; refusing to run. "
            "Use --allow-cpu only for the local Apple Silicon smoke.",
            file=sys.stderr,
        )
        return EXIT_ENV
    device = torch.device("cuda" if probe["cuda_available"] else "cpu")
    dtype_choice = select_dtype(probe["compute_capability"])
    if device.type == "cpu":
        print("WARNING: --allow-cpu set: CPU smoke mode, measurements are not venue numbers.",
              file=sys.stderr)
    print(f"pilot: device={device} ({probe['device_name'] or 'cpu'}) "
          f"dtype={dtype_choice.name} grad_scaler={dtype_choice.use_grad_scaler} "
          f"({dtype_choice.reason})")

    kill_step = int(args.steps * 0.4) if args.kill_resume_drill else None
    drill = None
    try:
        first = _train_segment(args, artifact_dir, device, dtype_choice, kill_step, log_path)
        if first["outcome"] == "completed" and kill_step is not None:
            # The kill step is past the end of a run too short to drill.
            print(f"drill skipped: --steps {args.steps} reaches the kill point "
                  f"({kill_step}) only at the end", file=sys.stderr)
        if first["outcome"] == "killed":
            snapshot = first["continuity_snapshot"]
            print(f"drill: simulated kill at step {first['step']}; "
                  "tearing down all state and resuming from checkpoint")
            _log_line(log_path, {"event": "kill", "step": first["step"],
                                 "note": "simulated process death; all state torn down"})
            del first
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()
            # Verify BEFORE resuming: the resumed segment prunes old
            # checkpoints (keep=args.keep) and would delete the pre-kill
            # checkpoint this verification reloads from disk.
            verification = _verify_resume(args, artifact_dir, snapshot)
            resumed = _train_segment(args, artifact_dir, device, dtype_choice, None, log_path)
            drill = {"kill_step": snapshot["step"],
                     "resumed_from_step": resumed["resumed_from_step"],
                     "continuity": verification}
            _log_line(log_path, {"event": "drill_result", **drill})
            print(f"drill: continuity {verification}")
            result = resumed
        else:
            result = first
    except _BudgetExhausted as budget:
        _log_line(log_path, {"event": "budget_exhausted", "step": budget.step})
        print(f"budget exhausted at step {budget.step}; checkpoint written", file=sys.stderr)
        return EXIT_BUDGET
    except KeyboardInterrupt:
        _log_line(log_path, {"event": "interrupted"})
        return EXIT_ERROR

    report = {
        "environment": probe,
        "dtype_choice": dtype_choice.reason,
        "steps_completed": result["step"],
        "final_loss": result["loss"],
        "peak_vram_mb": result["peak_vram_mb"],
        "performance": _summarize(result["step_times"], args.batch_size),
        "checkpoint_writes_s": [round(w["write_s"], 4) for w in result["checkpoint_writes"]],
        "drill": drill,
        "git_revision": git_revision(),
        "finished_at_unix": time.time(),
    }
    (artifact_dir / REPORT_FILE).write_text(json.dumps(report, indent=2, default=str) + "\n")
    _log_line(log_path, {"event": "finish", "steps": result["step"],
                         "final_loss": result["loss"]})
    print(f"pilot done: {result['step']} steps, final loss {result['loss']:.4f}, "
          f"report at {artifact_dir / REPORT_FILE}")
    return EXIT_OK


if __name__ == "__main__":
    raise SystemExit(main())
