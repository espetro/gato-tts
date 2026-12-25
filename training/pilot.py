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

Model backends (``--model-backend``): ``pocket`` is the real Pocket-TTS
training path from the pinned fork (training/pocket.py) and measures true
steps/s and VRAM; ``tiny`` is the local stand-in for CPU smoke tests;
``auto`` picks pocket on CUDA and tiny on CPU. Single GPU only, no DDP.
``CUDA_VISIBLE_DEVICES`` is honored via torch.
"""

from __future__ import annotations

import argparse
import contextlib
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
    drop_restart_checkpoints,
    latest_checkpoint,
    load_checkpoint,
    save_checkpoint,
)
from training.dtypesel import dtype_override, select_dtype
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
        "--device",
        choices=["auto", "cuda", "mps", "cpu"],
        default="auto",
        help="training device; auto resolves cuda > mps > cpu. An explicit "
        "accelerator choice fails loudly when unavailable. CPU execution "
        "still requires --allow-cpu regardless of how it was selected.",
    )
    parser.add_argument(
        "--dtype",
        choices=["fp32", "fp16", "bf16"],
        default=None,
        help="experimental dtype override bypassing the device policy table "
        "(e.g. bf16 autocast on MPS); the caller owns the numerics risk",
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
        "--train-preset",
        choices=["pilot", "es-finetune", "fr-finetune", "de-finetune",
                 "ko-finetune", "es-distill", "fr-distill", "de-distill"],
        default="pilot",
        help="pilot: venue measurement args (training/pocket.py build_train_args). "
        "es-finetune: first-shard es fine-tune (build_es_finetune_args); --lr is "
        "ignored, the preset fixes lr 2e-5 / muon 5e-4. ko-finetune: "
        "cross-language ko fine-tune off the english.yaml donor with the "
        "embedded ko tokenizer (build_ko_finetune_args). <lang>-distill: narrow "
        "student of the released model (build_lang_distill_args); needs "
        "--student-shape, --lr is ignored",
    )
    parser.add_argument("--student-shape", default=None,
                        help="<lang>-distill only: key of training.pocket.STUDENT_SHAPES")
    parser.add_argument("--student-text", default=None, choices=["ipa-es"],
                        help="<lang>-distill only: the student reads phonemes "
                        "(training/ipa.py) while the teacher reads spelling")
    parser.add_argument("--stop-step", type=int, default=None,
                        help="finish early at this step, keeping the --steps learning-rate "
                        "schedule; rerun without it to continue")
    parser.add_argument("--mps-restart-gb", type=float, default=None,
                        help="mps only: checkpoint and re-exec this process once the Metal "
                             "driver holds more than this many GiB (it grows without bound)")
    parser.add_argument("--valid-manifest", default=None,
                        help="<lang>-distill only: held-out latents manifest, scored at "
                        "every checkpoint")
    parser.add_argument(
        "--sample-sentences-file",
        default=None,
        help="text file, one sentence per non-empty line: the in-run ear-check "
        "utterances (es-finetune preset; required by that preset)",
    )
    parser.add_argument(
        "--grad-accum-steps",
        type=int,
        default=1,
        help="micro-batches per optimizer step (effective batch = batch_size x accum)",
    )
    parser.add_argument(
        "--max-seconds",
        type=float,
        default=None,
        help="wall-clock budget; on exhaustion a checkpoint is written and exit code is 3",
    )
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument(
        "--model-backend",
        choices=["auto", "tiny", "pocket"],
        default="auto",
        help="auto: pocket on CUDA, tiny on CPU. pocket needs --manifest and the pinned fork",
    )
    parser.add_argument(
        "--manifest",
        default=None,
        help="train JSONL manifest (pocket backend): upstream schema "
        '{"path", "duration", "transcript"}; Mimi latents are precomputed from it',
    )
    parser.add_argument(
        "--fork-path",
        default=None,
        help="pocket-tts fork checkout (default: $POCKET_TTS_FORK or the local cache)",
    )
    parser.add_argument("--model-width", type=int, default=None, help="tiny backend only: width")
    parser.add_argument(
        "--invariant-hash",
        default=os.environ.get("RUNCONFIG_INVARIANT_HASH"),
        help="runconfig invariant hash (training/runconfig.py): ties this artifact "
        "to the MPS proof that validated the same training semantics. Also read "
        "from $RUNCONFIG_INVARIANT_HASH.",
    )
    parser.add_argument("--model-layers", type=int, default=None, help="tiny backend only: depth")
    return parser.parse_args(argv)


def probe_environment() -> dict:
    """Everything the accelerator assertion and the dtype decision need."""
    cuda_available = torch.cuda.is_available()
    nvidia_smi = shutil.which("nvidia-smi")
    device_count = torch.cuda.device_count() if cuda_available else 0
    compute_capability = None
    device_name = None
    if cuda_available:
        capability = torch.cuda.get_device_capability(0)
        compute_capability = (int(capability[0]), int(capability[1]))
        device_name = torch.cuda.get_device_name(0)
    try:
        mps_available = bool(torch.backends.mps.is_available())
    except AttributeError:
        mps_available = False
    auto_device = "cuda" if cuda_available else ("mps" if mps_available else "cpu")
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
        "mps_available": mps_available,
        "auto_device": auto_device,
        "dtype": asdict(select_dtype(auto_device, compute_capability)),
    }


def resolve_device(requested: str, cuda_available: bool, mps_available: bool) -> str:
    """Resolve the --device flag to a device type, failing loud on absence.

    Pure logic, torch-free, unit-testable. ``requested`` is one of
    "auto", "cuda", "mps", "cpu"; returns "cuda", "mps" or "cpu".
    """
    if requested == "cpu":
        return "cpu"
    if requested == "cuda":
        if not cuda_available:
            raise RuntimeError(
                "--device cuda requested but torch.cuda.is_available() is false"
            )
        return "cuda"
    if requested == "mps":
        if not mps_available:
            raise RuntimeError(
                "--device mps requested but torch.backends.mps.is_available() is false"
            )
        return "mps"
    if requested == "auto":
        if cuda_available:
            return "cuda"
        if mps_available:
            return "mps"
        return "cpu"
    raise RuntimeError(f"unknown --device value: {requested!r}")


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
    def __init__(self, step: int, finalized: dict | None = None):
        self.step = step
        self.finalized = finalized


# --- model backends ---


class TinyBackend:
    """Stand-in model for the CPU smoke: synthetic batches, flow-matching MSE.

    Measures plumbing, not the venue. See training/tinymodel.py.
    """

    name = "tiny"

    def __init__(self, args: argparse.Namespace, device: torch.device):
        config = tiny_cpu_config() if device.type == "cpu" else TinyFlowConfig()
        if args.model_width is not None:
            config.width = args.model_width
        if args.model_layers is not None:
            config.layers = args.model_layers
        self.config = config
        self.device = device
        self.model = TinyFlowModel(config).to(device)
        self.optimizer = torch.optim.AdamW(self.model.parameters(), lr=args.lr)
        self.scaler = None
        self.batch_size = args.batch_size
        self.sampler = SyntheticSampler(
            args.batch_size, config.seq_len, config.latent_dim, config.vocab,
            seed=args.seed, device=device,
        )

    @property
    def dtype_torch(self) -> torch.dtype:
        return torch.float32

    def step(self) -> tuple[float, int]:
        tokens, latents, noise, t = self.sampler.next_batch()
        self.optimizer.zero_grad(set_to_none=True)
        loss = flow_loss(self.model, tokens, latents, noise, t)
        loss.backward()
        self.optimizer.step()
        return loss.item(), self.batch_size

    def position(self) -> dict:
        return self.sampler.state_dict()

    def restore_position(self, position: dict) -> None:
        self.sampler.load_state_dict(position)

    def config_summary(self) -> dict:
        return {"backend": "tiny", **self.config.to_dict()}


def resolve_backend(
    args: argparse.Namespace,
    device: torch.device,
    dtype_choice,
    resume: bool,
) -> "TinyBackend | object":
    """Build the training backend for this run, including fork validation."""
    backend_name = args.model_backend
    if backend_name == "auto":
        backend_name = "pocket" if device.type in ("cuda", "mps") else "tiny"
    if backend_name == "tiny":
        return TinyBackend(args, device)
    if device.type not in ("cuda", "mps"):
        raise RuntimeError(
            "pocket backend measures real training and needs CUDA; "
            "use --model-backend tiny for the CPU smoke"
        )
    if not args.manifest:
        raise RuntimeError("pocket backend requires --manifest (train JSONL)")
    from training import pocket as fork_glue

    fork = fork_glue.resolve_fork(args.fork_path)
    modules = fork_glue.load_fork_modules(fork)
    if args.train_preset == "ko-finetune":
        # Cross-language recipe (build_ko_finetune_args): english.yaml donor,
        # embedded ko tokenizer override, reset text embedding. Deliberately
        # not routed through FINETUNE_LANG_CONFIGS, which maps only the
        # same-language es/fr/de presets.
        if not args.sample_sentences_file:
            raise RuntimeError(
                "ko-finetune preset requires --sample-sentences-file "
                "(the in-run ear-check utterances)"
            )
        train_args = fork_glue.build_ko_finetune_args(
            modules,
            args.manifest,
            sample_sentences=_sample_sentences(args.sample_sentences_file),
            run_dir=Path(args.artifact_dir) / "run",
            steps=args.steps,
            batch_size=args.batch_size,
            grad_accum_steps=args.grad_accum_steps,
            seed=args.seed,
        )
    elif args.train_preset.endswith("-distill"):
        if args.student_shape not in fork_glue.STUDENT_SHAPES:
            raise RuntimeError(
                f"{args.train_preset} needs --student-shape, one of "
                f"{sorted(fork_glue.STUDENT_SHAPES)}")
        train_args = fork_glue.build_lang_distill_args(
            args.train_preset[: -len("-distill")],
            args.student_shape,
            modules,
            fork,
            args.manifest,
            sample_sentences=(_sample_sentences(args.sample_sentences_file)
                              if args.sample_sentences_file else []),
            run_dir=Path(args.artifact_dir) / "run",
            steps=args.steps,
            batch_size=args.batch_size,
            grad_accum_steps=args.grad_accum_steps,
            seed=args.seed,
        )
    elif args.train_preset.endswith("-finetune"):
        finetune_lang = args.train_preset[: -len("-finetune")]
        if finetune_lang not in fork_glue.FINETUNE_LANG_CONFIGS:
            raise RuntimeError(
                f"no finetune preset for language {finetune_lang!r}: "
                f"supported: {sorted(fork_glue.FINETUNE_LANG_CONFIGS)}"
            )
        if not args.sample_sentences_file:
            raise RuntimeError(
                f"{args.train_preset} preset requires --sample-sentences-file "
                "(the in-run ear-check utterances)"
            )
        train_args = fork_glue.build_lang_finetune_args(
            finetune_lang,
            modules,
            args.manifest,
            sample_sentences=_sample_sentences(args.sample_sentences_file),
            run_dir=Path(args.artifact_dir) / "run",
            steps=args.steps,
            batch_size=args.batch_size,
            grad_accum_steps=args.grad_accum_steps,
            seed=args.seed,
        )
    else:
        train_args = fork_glue.build_train_args(
            modules, args.manifest, args.steps, args.batch_size, args.lr, args.seed,
            grad_accum_steps=args.grad_accum_steps,
        )
    # The presets write model_config relative to the fork root
    # ("pocket_tts/config/<lang>.yaml"), but the training subprocess runs with
    # cwd=shard-dir because manifest clip paths are relative to it (es-train
    # v1, execution-discovered). Anchor the config path at the fork instead.
    mc = getattr(train_args, "model_config", None)
    if mc is not None and not Path(str(mc)).is_absolute():
        try:
            train_args.model_config = str(Path(fork) / str(mc))
        except (TypeError, AttributeError):
            object.__setattr__(train_args, "model_config", str(Path(fork) / str(mc)))
    backend = fork_glue.PocketBackend.create(
        modules, train_args, device, dtype_choice, student_text=args.student_text)
    if not resume:
        # First leg: Mimi-encode the shard into upstream latent format, then
        # point the loader at the latent manifest. CC-BY research-only codec,
        # measurement use only (module docstring of training/pocket.py).
        latents_jsonl = fork_glue.precompute_latents(
            modules, backend.args, backend.mimi, device
        )
        backend.reset_loader(modules, latents_jsonl)
    else:
        latents_jsonl = _latents_manifest_path(args.manifest)
        if not Path(latents_jsonl).exists():
            raise RuntimeError(
                f"resume requested but latent manifest {latents_jsonl} is missing; "
                "the precompute leg must complete before a resume can attach"
            )
        if Path(latents_jsonl) != Path(backend.args.data.train_jsonl):
            backend.reset_loader(modules, latents_jsonl)
    return backend


def _sample_sentences(path: str) -> list[str]:
    """Ear-check utterances: one sentence per non-empty line."""
    return [
        line.strip()
        for line in Path(path).read_text().splitlines()
        if line.strip()
    ]


def _latents_manifest_path(manifest: str) -> str:
    path = Path(manifest)
    return str(path.with_name(path.stem + "_latents" + path.suffix))


# --- training segments ---


def _mps_driver_gb() -> float:
    return torch.mps.driver_allocated_memory() / 2**30


def _memory_restart_due(limit_gb: float | None, device, steps_this_process: int) -> bool:
    """The Metal driver keeps memory torch.mps.empty_cache() cannot release; the
    2026-12-25 distillation died at 30 GiB after 1081 steps with 5.4 GiB in use.
    The step floor keeps a limit set below the working set from looping."""
    if limit_gb is None or device.type != "mps" or steps_this_process < 25:
        return False
    return _mps_driver_gb() > limit_gb


def _reexec() -> None:
    sys.stdout.flush()
    sys.stderr.flush()
    # Metal opens its shader caches without close-on-exec, about six files per restart.
    for fd in map(int, os.listdir("/dev/fd")):
        if fd > 2:
            with contextlib.suppress(OSError):  # the listing's own descriptor is gone
                os.set_inheritable(fd, False)
    os.execv(sys.executable, [sys.executable, "-m", "training.pilot", *sys.argv[1:]])


def _config_hash(args, backend_name: str) -> str:
    return config_hash(
        {"steps": args.steps, "seed": args.seed, "batch_size": args.batch_size,
         "lr": args.lr, "backend": backend_name,
         "train_preset": args.train_preset,
         **({"student_shape": args.student_shape} if args.student_shape else {}),
         **({"student_text": args.student_text} if args.student_text else {}),
         "grad_accum_steps": args.grad_accum_steps}
    )


def _payload(args, backend, step: int, dtype_choice) -> dict:
    return {
        "step": step,
        "model": backend.model.state_dict(),
        "optimizer": backend.optimizer.state_dict(),
        "scaler": backend.scaler.state_dict() if backend.scaler is not None else None,
        "rng": _rng_snapshot(),
        "sampler": backend.position(),
        "ema": backend.ema_state_dict() if hasattr(backend, "ema_state_dict") else None,
        "config": backend.config_summary(),
        "config_hash": _config_hash(args, backend.name),
        "invariant_hash": args.invariant_hash,
        "git_revision": git_revision(),
        "dtype": dtype_choice.name,
    }


def _snapshot_continuity(backend, step: int) -> dict:
    return {
        "step": step,
        "param_sha256": param_sha256(backend.model),
        "rng_sha256": _rng_sha(_rng_snapshot()),
        "position": backend.position(),
    }


def _verify_continuity(backend, step: int, snapshot: dict) -> dict:
    """Compare a freshly-resumed backend against the pre-kill snapshot.

    Bitwise equality is expected on CPU and on CUDA with deterministic
    settings; any mismatch is reported, not hidden.
    """
    checks = {
        "step_match": step == snapshot["step"],
        "params_match": param_sha256(backend.model) == snapshot["param_sha256"],
        "rng_match": _rng_sha(_rng_snapshot()) == snapshot["rng_sha256"],
        "position_match": backend.position() == snapshot["position"],
    }
    checks["all_match"] = all(checks.values())
    return checks


def _finalize_run(args, artifact_dir: Path, backend, step: int) -> dict | None:
    """Export the pocket-tts safetensors artifact and synthesize the ear-check
    samples from the current weights. Backend-agnostic: no-op for backends
    without the export capability (tiny backend, pilot preset)."""
    if not hasattr(backend, "export_safetensors"):
        return None
    export_path = artifact_dir / "model.safetensors"
    backend.export_safetensors(export_path)
    samples = []
    if hasattr(backend, "synthesize_samples"):
        samples = backend.synthesize_samples(artifact_dir, step)
    return {"model_safetensors": str(export_path), "samples_step": step,
            "samples": samples}


def _train_segment(
    args: argparse.Namespace,
    artifact_dir: Path,
    device: torch.device,
    dtype_choice,
    kill_step: int | None,
    log_path: Path,
    expected_snapshot: dict | None = None,
    finalize: bool = False,
) -> dict:
    """Train from the newest checkpoint (or from scratch) to args.steps.

    With ``kill_step`` set, returns at that step after writing a checkpoint
    and snapshotting continuity references, simulating a process kill. With
    ``expected_snapshot`` set (the resume leg), verifies continuity against
    it immediately after restoring from disk, before any further step. With
    ``finalize`` set (the run's last leg), exports model.safetensors and the
    ear-check samples from the final weights. All training state is local to
    this function so the kill drill tears it down for real.
    """
    ckpt_dir = artifact_dir / CHECKPOINT_SUBDIR
    resume_path = latest_checkpoint(ckpt_dir)
    backend = resolve_backend(args, device, dtype_choice, resume=resume_path is not None)

    if backend.name == "pocket":
        # Data-validity preflight (void-training incident, 2026-12-23): the
        # latents the model is about to train on must carry real variance.
        # Runs after precompute on the first leg and on every resume leg —
        # a corrupt store fails here, before optimizer steps burn GPU-hours.
        from training import pocket as fork_glue

        latents_manifest = Path(backend.args.data.train_jsonl)
        if "_latents" in latents_manifest.name:
            try:
                smoke = fork_glue.latent_validity_smoke(latents_manifest)
            except fork_glue.LatentValidityError as exc:
                _log_line(log_path, {
                    "event": "latent_validity_smoke_failed",
                    "manifest": str(latents_manifest), "error": str(exc)})
                raise
            _log_line(log_path, {"event": "latent_validity_smoke",
                                 "manifest": str(latents_manifest), **smoke})
        else:
            _log_line(log_path, {"event": "latent_validity_smoke_skipped",
                                 "train_jsonl": str(latents_manifest)})

    resumed_from_step = 0
    continuity = None
    if resume_path is not None:
        payload = load_checkpoint(resume_path)
        if payload.get("config_hash") != _config_hash(args, backend.name):
            _log_line(log_path, {"event": "config_mismatch_warning",
                                 "checkpoint": str(resume_path)})
        backend.model.load_state_dict(payload["model"])
        backend.optimizer.load_state_dict(payload["optimizer"])
        if backend.scaler is not None and payload.get("scaler") is not None:
            backend.scaler.load_state_dict(payload["scaler"])
        _rng_restore(payload["rng"])
        backend.restore_position(payload["sampler"])
        if hasattr(backend, "load_ema"):
            backend.load_ema(payload.get("ema"))
        resumed_from_step = payload["step"]
        if expected_snapshot is not None:
            continuity = _verify_continuity(backend, resumed_from_step, expected_snapshot)
        _log_line(log_path, {"event": "resume", "step": resumed_from_step,
                             "checkpoint": str(resume_path),
                             "continuity": continuity})

    distilling = args.train_preset.endswith("-distill") and backend.name == "pocket"
    if distilling and resume_path is None:
        _log_line(log_path, {"event": "seed_student", "z_fit_residual": round(backend.seed_student(), 4)})
        if args.valid_manifest:
            _log_line(log_path, {"event": "valid", "step": 0,
                                 **backend.validate(args.valid_manifest)})

    last_step = min(args.steps, args.stop_step or args.steps)
    step_times: list[float] = []
    step_rows: list[int] = []
    peak_vram_mb = 0.0
    checkpoint_writes: list[dict] = []
    segment_start = time.perf_counter()
    loss = None

    for step in range(resumed_from_step + 1, last_step + 1):
        step_start = time.perf_counter()
        loss, rows = backend.step()
        step_s = time.perf_counter() - step_start
        step_times.append(step_s)
        step_rows.append(rows)
        if device.type == "cuda":
            peak_vram_mb = max(peak_vram_mb, torch.cuda.max_memory_allocated() / 2**20)
            torch.cuda.reset_peak_memory_stats()
        elif device.type == "mps":
            peak_vram_mb = max(peak_vram_mb, torch.mps.current_allocated_memory() / 2**20)
        _log_line(log_path, {
            "event": "step", "step": step, "loss": round(loss, 6),
            "s_per_step": round(step_s, 4), "peak_vram_mb": round(peak_vram_mb, 1),
            "rows_per_s": round(rows / step_s, 1),
            **({"driver_gb": round(_mps_driver_gb(), 2)} if device.type == "mps" else {}),
            **getattr(backend, "last_metrics", {}),
        })

        if kill_step is not None and step == kill_step:
            payload = _payload(args, backend, step, dtype_choice)
            path, write_s = save_checkpoint(ckpt_dir, step, payload, keep=args.keep)
            _log_line(log_path, {"event": "checkpoint", "step": step, "path": str(path),
                                 "write_s": round(write_s, 4), "reason": "pre-kill drill"})
            return {
                "outcome": "killed",
                "step": step,
                "loss": loss,
                "continuity_snapshot": _snapshot_continuity(backend, step),
                "peak_vram_mb": peak_vram_mb,
                "step_times": step_times,
                "step_rows": step_rows,
                "checkpoint_writes": checkpoint_writes,
                "resumed_from_step": resumed_from_step,
            }

        if step % args.ckpt_every == 0 or step == last_step:
            payload = _payload(args, backend, step, dtype_choice)
            path, write_s = save_checkpoint(ckpt_dir, step, payload, keep=args.keep)
            checkpoint_writes.append({"step": step, "write_s": write_s, "path": str(path)})
            _log_line(log_path, {"event": "checkpoint", "step": step, "path": str(path),
                                 "write_s": round(write_s, 4), "reason": "cadence"})
            if distilling and args.valid_manifest:
                _log_line(log_path, {"event": "valid", "step": step,
                                     **backend.validate(args.valid_manifest)})
            if (
                args.sample_sentences_file
                and hasattr(backend, "synthesize_samples")
                and step != last_step
            ):
                # In-run ear check at each checkpoint cadence (the final step's
                # synthesis happens in the finalize pass below). Synthesis
                # consumes one loader batch; total consumption stays a pure
                # function of the step count, so kill-resume reproducibility
                # of the training stream is unaffected.
                sample_dir = artifact_dir / "samples" / f"step{step:08d}"
                wavs = backend.synthesize_samples(sample_dir, step)
                _log_line(log_path, {"event": "samples", "step": step,
                                     "dir": str(sample_dir), "wavs": wavs})

        if (
            step < last_step
            and _memory_restart_due(args.mps_restart_gb, device, step - resumed_from_step)
        ):
            held = _mps_driver_gb()
            if step % args.ckpt_every != 0:  # else the cadence block just wrote it
                # +1: this one is temporary and must not cost a regular checkpoint
                save_checkpoint(ckpt_dir, step, _payload(args, backend, step, dtype_choice),
                                keep=args.keep + 1)
            drop_restart_checkpoints(ckpt_dir, args.ckpt_every, step)
            _log_line(log_path, {"event": "memory_restart", "step": step,
                                 "driver_gb": round(held, 2)})
            _reexec()

        if args.max_seconds is not None and time.perf_counter() - segment_start > args.max_seconds:
            payload = _payload(args, backend, step, dtype_choice)
            save_checkpoint(ckpt_dir, step, payload, keep=args.keep)
            finalized = None
            if finalize:
                finalized = _finalize_run(args, artifact_dir, backend, step)
                _log_line(log_path, {"event": "finalize", "step": step, **(finalized or {})})
            raise _BudgetExhausted(step, finalized)

    finalized = None
    if finalize:
        finalized = _finalize_run(args, artifact_dir, backend, last_step)
        _log_line(log_path, {"event": "finalize", "step": last_step, **(finalized or {})})
    return {
        "outcome": "completed",
        "step": last_step,
        "loss": loss,
        "peak_vram_mb": peak_vram_mb,
        "step_times": step_times,
        "step_rows": step_rows,
        "checkpoint_writes": checkpoint_writes,
        "resumed_from_step": resumed_from_step,
        "resume_continuity": continuity,
        "finalized": finalized,
    }


def _summarize(times: list[float], batch_rows: list[int]) -> dict:
    if not times:
        return {"median_s_per_step": None, "mean_rows_per_s": None}
    ordered = sorted(times)
    total_rows = sum(batch_rows) if batch_rows else None
    return {
        "median_s_per_step": round(ordered[len(ordered) // 2], 4),
        "mean_rows_per_s": round(total_rows / sum(times), 1) if total_rows else None,
    }


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.steps < 1:
        print("error: --steps must be >= 1", file=sys.stderr)
        return EXIT_ERROR
    artifact_dir = Path(args.artifact_dir)
    probe = probe_environment()

    if args.dry_run:
        backend_name = args.model_backend
        if backend_name == "auto":
            backend_name = "pocket" if probe["auto_device"] in ("cuda", "mps") else "tiny"
        plan = {
            "command": f"python -m training.pilot --steps {args.steps}"
            + (" --kill-resume-drill" if args.kill_resume_drill else ""),
            "model_backend": backend_name,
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

    try:
        device_type = resolve_device(
            args.device, probe["cuda_available"], probe["mps_available"],
        )
    except RuntimeError as exc:
        _log_line(log_path, {"event": "device_resolution_failed", "error": str(exc),
                             "probe": probe})
        print(f"FATAL: {exc}", file=sys.stderr)
        return EXIT_ENV
    device = torch.device(device_type)
    # Accelerator assertion, unchanged for the CUDA venue: a Kaggle session
    # that lost its GPU must die at step 0 rather than burn hours silently.
    # MPS is itself an accelerator (Apple Silicon is a real training venue
    # for this project), so only CPU resolution ever refuses.
    accel_ok = (
        device_type == "mps"
        or (device_type == "cuda" and probe["cuda_available"] and probe["nvidia_smi_present"])
    )
    if not accel_ok and not args.allow_cpu:
        _log_line(log_path, {"event": "gpu_assertion_failed", "probe": probe,
                             "resolved_device": device_type})
        print(
            "FATAL: accelerator assertion failed at step 0: "
            f"resolved_device={device_type} "
            f"cuda_available={probe['cuda_available']} "
            f"mps_available={probe['mps_available']} "
            f"nvidia_smi_present={probe['nvidia_smi_present']}. "
            "Silent CPU fallback is a documented failure mode; refusing to run. "
            "Use --allow-cpu only for the local smoke, or --device mps on Apple Silicon.",
            file=sys.stderr,
        )
        return EXIT_ENV
    if args.dtype is not None:
        dtype_choice = dtype_override(device_type, args.dtype)
    else:
        dtype_choice = select_dtype(device_type, probe["compute_capability"])
    if device.type == "cpu":
        print("WARNING: --allow-cpu set: CPU smoke mode, measurements are not venue numbers.",
              file=sys.stderr)
    device_label = probe["device_name"] or ("apple-silicon" if device_type == "mps" else "cpu")
    print(f"pilot: device={device} ({device_label}) "
          f"dtype={dtype_choice.name} grad_scaler={dtype_choice.use_grad_scaler} "
          f"({dtype_choice.reason})")

    kill_step = int(args.steps * 0.4) if args.kill_resume_drill else None
    drill = None
    try:
        # finalize only on the run's last leg: the kill-drill leg checkpoints
        # and dies without exporting.
        first = _train_segment(args, artifact_dir, device, dtype_choice, kill_step, log_path,
                               finalize=kill_step is None)
        if first["outcome"] == "completed" and kill_step is not None:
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
            resumed = _train_segment(args, artifact_dir, device, dtype_choice, None,
                                     log_path, expected_snapshot=snapshot, finalize=True)
            continuity = resumed.get("resume_continuity") or {}
            drill = {"kill_step": snapshot["step"],
                     "resumed_from_step": resumed["resumed_from_step"],
                     "continuity": continuity}
            _log_line(log_path, {"event": "drill_result", **drill})
            print(f"drill: continuity {continuity}")
            result = resumed
        else:
            result = first
    except _BudgetExhausted as budget:
        _log_line(log_path, {"event": "budget_exhausted", "step": budget.step})
        print(f"budget exhausted at step {budget.step}; checkpoint written", file=sys.stderr)
        if budget.finalized:
            (artifact_dir / REPORT_FILE).write_text(json.dumps(
                {"steps_completed": budget.step, "finalized": budget.finalized,
                 "invariant_hash": args.invariant_hash,
                 "git_revision": git_revision(), "finished_at_unix": time.time(),
                 "budget_exhausted": True}, indent=2, default=str) + "\n")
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
        "performance": _summarize(result["step_times"], result["step_rows"]),
        "checkpoint_writes_s": [round(w["write_s"], 4) for w in result["checkpoint_writes"]],
        "drill": drill,
        "train_preset": args.train_preset,
        "export": result.get("finalized"),
        "invariant_hash": args.invariant_hash,
        "git_revision": git_revision(),
        "finished_at_unix": time.time(),
    }
    (artifact_dir / REPORT_FILE).write_text(json.dumps(report, indent=2, default=str) + "\n")
    _log_line(log_path, {"event": "finish", "steps": result["step"],
                         "final_loss": result["loss"]})
    loss_str = f"{result['loss']:.4f}" if result['loss'] is not None else "n/a"
    print(f"pilot done: {result['step']} steps, final loss {loss_str}, "
          f"report at {artifact_dir / REPORT_FILE}")
    return EXIT_OK


if __name__ == "__main__":
    raise SystemExit(main())
