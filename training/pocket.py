"""Glue between the pilot loop and the pinned kyutai-labs/pocket-tts fork.

This module is the ONLY place the pilot touches upstream training code. The
fork is a git checkout of kyutai-labs/pocket-tts at an exact commit (pinned
below, recorded in docs/decisions.md); it is cloned at remote-venue bootstrap
and its repo root goes on sys.path, which is how upstream's own `training`
package and `pocket_tts` resolve. Our pilot modules are overlaid into the same
`training` package by the bootstrap (see ops/kaggle/pilot/assemble.py), so
upstream's absolute `from training.x import ...` imports keep working.

License boundary (docs/provenance-register.md): the Mimi codec weights loaded
by this glue (via the model config's weights_path) are CC-BY-4.0 and
research-only. The pilot is a measurement exercise; nothing it produces enters
a shipping chain. Milestone 2 real training is blocked until the codec audit
resolves (docs/decisions.md).

Upstream deviations applied here, per the stack doc's commodity-GPU controls:

- autocast dtype follows OUR compute-capability policy (training/dtypesel.py):
  upstream hard-codes bf16 autocast, which is ~4x slower on T4-class GPUs.
  fp16 on cc < 8 runs with a GradScaler; upstream has no scaler at all.
- everything else (model construction, flow loss, dataloader, optimizer)
  is upstream code called unmodified.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType, SimpleNamespace

FORK_REPO = "https://github.com/kyutai-labs/pocket-tts"
FORK_PIN = "796abfa0037a4172e9334566b3cfbf6df8eec240"
MIT_LICENSE_MARKER = "Permission is hereby granted, free of charge, to any"

# The measurement shape is the released 6-layer d1024 English architecture
# (pocket_tts/config/english.yaml at the pin), unmodified: the pilot measures
# the venue on the architecture real training will use.
PILOT_MODEL_OVERRIDES: dict[str, object] = {}

FORK_PATH_ENV = "POCKET_TTS_FORK"
DEFAULT_FORK_CACHE = Path.home() / ".cache" / "tiny-tts" / "pocket-tts-fork"

RESEARCH_ONLY_NOTE = (
    "Mimi codec weights are CC-BY-4.0 research-only "
    "(docs/provenance-register.md); pilot measurement use only."
)


class ForkError(RuntimeError):
    """The pinned pocket-tts fork is missing, unpinned, or not the MIT repo."""


def resolve_fork(path: str | os.PathLike | None = None) -> Path:
    """Where the fork checkout lives: explicit arg, env var, or local cache."""
    candidate = path or os.environ.get(FORK_PATH_ENV) or DEFAULT_FORK_CACHE
    return Path(candidate).expanduser().resolve()


def validate_fork(path: Path) -> str:
    """Assert the checkout is the pinned upstream repo; return the short rev.

    Raises ForkError with the specific problem. Checks: checkout shape,
    git revision (when .git is present), and the MIT license text.
    """
    if not (path / "training" / "modules" / "builders.py").exists():
        raise ForkError(
            f"{path} does not look like the pocket-tts repo "
            "(training/modules/builders.py missing); clone it: "
            f"git clone {FORK_REPO} && git checkout {FORK_PIN}"
        )
    if (path / ".git").exists():
        try:
            out = subprocess.run(
                ["git", "rev-parse", "HEAD"],
                cwd=path, capture_output=True, text=True, timeout=30,
            )
        except Exception as error:  # pragma: no cover - git absent/broken
            raise ForkError(f"cannot run git in {path}: {error}") from error
        if out.returncode != 0 or not out.stdout.strip().startswith(FORK_PIN):
            raise ForkError(
                f"{path} is at {out.stdout.strip() or 'unknown'}, expected the "
                f"pinned fork {FORK_PIN}; run: git -C {path} fetch origin && "
                f"git -C {path} checkout {FORK_PIN}"
            )
    license_text = (path / "LICENSE").read_text(errors="replace")
    if MIT_LICENSE_MARKER not in license_text:
        raise ForkError(f"{path}/LICENSE does not contain the expected MIT text")
    return FORK_PIN[:12]


def load_fork_modules(path: Path) -> SimpleNamespace:
    """Import the fork's training modules. Requires fork deps installed.

    Adds the fork root to sys.path (idempotent) and returns the imported
    modules under short names. Only importable in an environment with the
    fork's runtime deps (torch, numpy>=2, pydantic, sentencepiece, ...).
    """
    validate_fork(path)
    root = str(path)
    if root not in sys.path:
        sys.path.insert(0, root)
    import training.args as fork_args  # noqa: E402  (fork's package, not ours)
    import training.dataloader as fork_dataloader  # noqa: E402
    import training.modules.builders as fork_builders  # noqa: E402
    import training.train_utils as fork_train_utils  # noqa: E402

    return SimpleNamespace(
        args=fork_args,
        dataloader=fork_dataloader,
        builders=fork_builders,
        train_utils=fork_train_utils,
    )


def build_train_args(
    modules: SimpleNamespace,
    manifest: str,
    steps: int,
    batch_size: int,
    lr: float,
    seed: int,
    max_duration_sec: float = 10.0,
    max_voice_prompt_sec: float = 3.0,
) -> object:
    """A TrainArgs for the pilot: released English config, AdamW, no compile.

    Quality knobs that do not affect measurement are set to cheap values;
    the architecture, flow loss, dataloader and optimizer are upstream.
    """
    fork_args = modules.args
    return fork_args.TrainArgs(
        data=fork_args.DataArgs(
            train_jsonl=manifest,
            valid_jsonl=manifest,
            max_duration_sec=max_duration_sec,
            max_voice_prompt_sec=max_voice_prompt_sec,
            precompute=False,  # the pilot precomputes explicitly, then points here
        ),
        flow=fork_args.FlowArgs(type="lsd", kwargs={}),
        optim=fork_args.OptimArgs(
            lr=lr, schedule="constant", warmup_steps=10, type="adamw"
        ),
        model_config="pocket_tts/config/english.yaml",
        model_overrides=dict(PILOT_MODEL_OVERRIDES),
        start_from_pretrained=False,
        batch_size=batch_size,
        grad_accum_steps=1,
        max_steps=steps,
        seed=seed,
        stats_ema_steps=20,
        compile=False,
        sample_sentences=[],
        run_dir=Path("runs/pilot"),
    )


@dataclass
class PocketBackend:
    """One-step trainer over the real Pocket-TTS model, loss and dataloader.

    Owns model, Mimi codec, optimizer, loader iterator and scaler state so
    the pilot loop can treat it like the tiny backend: step(), position()
    for checkpoints, restore() for resume.
    """

    model: object  # training.modules.model.TrainableTTS
    mimi: object  # pocket_tts.models.mimi.MimiModel
    optimizer: object
    loader_iter: object
    device: object
    dtype_choice: object
    scaler: object | None
    args: object
    config: object
    modules: object | None = None
    batches_consumed: int = 0
    steps_done: int = 0

    name = "pocket"

    @classmethod
    def create(
        cls,
        modules: SimpleNamespace,
        train_args: object,
        device: object,
        dtype_choice: object,
    ) -> "PocketBackend":
        import torch

        model, mimi, config = modules.builders.build_models(train_args)
        optimizer = modules.train_utils.build_optimizer(model, train_args, device, 0)
        mimi.to(device)
        model.to(device)
        loader = modules.dataloader.DataLoader(
            jsonl=train_args.data.train_jsonl,
            tokenize=model.flow_lm.conditioner.tokenizer.encode,
            batch_size=train_args.batch_size,
            sample_rate=mimi.sample_rate,
            frame_rate=mimi.frame_rate,
            max_duration_sec=train_args.data.max_duration_sec,
            max_voice_prompt_sec=train_args.data.max_voice_prompt_sec,
            rank=0,
            world_size=1,
            seed=train_args.seed,
            shuffle=train_args.data.shuffle,
            num_bucket_batches=train_args.data.num_bucket_batches,
            prompt_trim_max_sec=train_args.data.prompt_trim_max_sec,
            final_punct_dropout=train_args.data.final_punct_dropout,
        )
        scaler = (
            torch.cuda.amp.GradScaler()
            if device.type == "cuda" and dtype_choice.use_grad_scaler
            else None
        )
        return cls(
            model=model,
            mimi=mimi,
            optimizer=optimizer,
            loader_iter=iter(loader),
            device=device,
            dtype_choice=dtype_choice,
            scaler=scaler,
            args=train_args,
            config=config,
            modules=modules,
        )

    def reset_loader(self, modules: SimpleNamespace, jsonl: str) -> None:
        """Point the loader at a (new) manifest, resetting batch position.

        Used after Mimi latent precompute swaps the audio manifest for the
        latent one on the first leg of a run.
        """
        self.args.data.train_jsonl = str(jsonl)
        loader = modules.dataloader.DataLoader(
            jsonl=str(jsonl),
            tokenize=self.model.flow_lm.conditioner.tokenizer.encode,
            batch_size=self.args.batch_size,
            sample_rate=self.mimi.sample_rate,
            frame_rate=self.mimi.frame_rate,
            max_duration_sec=self.args.data.max_duration_sec,
            max_voice_prompt_sec=self.args.data.max_voice_prompt_sec,
            rank=0,
            world_size=1,
            seed=self.args.seed,
            shuffle=self.args.data.shuffle,
            num_bucket_batches=self.args.data.num_bucket_batches,
            prompt_trim_max_sec=self.args.data.prompt_trim_max_sec,
            final_punct_dropout=self.args.data.final_punct_dropout,
        )
        self.loader_iter = iter(loader)
        self.batches_consumed = 0

    def step(self) -> tuple[float, int]:
        """One optimizer step: real batch, real flow loss. Returns (loss, rows)."""
        import torch

        batch = next(self.loader_iter)
        self.batches_consumed += 1
        latents, mask, text_tokens, voice_prompt_latents, num_frames = (
            self.modules_encode(batch)
        )
        autocast_dtype = (
            getattr(torch, self.dtype_choice.torch_dtype)
            if self.device.type == "cuda"
            else torch.float32
        )
        self.optimizer.zero_grad(set_to_none=True)
        with torch.autocast(
            device_type=self.device.type, dtype=autocast_dtype,
            enabled=self.device.type == "cuda",
        ):
            loss, _metrics = self.model(
                latents,
                mask,
                text_tokens,
                voice_prompt_latents,
                update_stats=self.steps_done < self.args.stats_ema_steps,
                num_voice_prompt_frames=num_frames,
            )
        if self.scaler is not None:
            self.scaler.scale(loss).backward()
            self.scaler.unscale_(self.optimizer)
        else:
            loss.backward()
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.args.optim.max_norm)
        if self.scaler is not None:
            self.scaler.step(self.optimizer)
            self.scaler.update()
        else:
            self.optimizer.step()
        self.steps_done += 1
        return loss.item(), self.args.batch_size

    def modules_encode(self, batch):
        from training.dataloader import encode_batch  # fork's, overlaid package

        return encode_batch(self.mimi, batch, self.device)

    def position(self) -> dict:
        return {"batches_consumed": self.batches_consumed}

    def restore_position(self, position: dict) -> None:
        """Re-advance the loader to a checkpointed batch count.

        The loader's shuffle is seeded, so replaying consumed batches
        reproduces the stream exactly (stricter than upstream, which only
        resumes at epoch granularity).
        """
        target = position["batches_consumed"]
        while self.batches_consumed < target:
            next(self.loader_iter)
            self.batches_consumed += 1

    def fingerprint(self) -> str:
        from training.tinymodel import param_sha256

        return param_sha256(self.model)


def precompute_latents(modules: SimpleNamespace, train_args: object,
                       mimi: object, device: object) -> str:
    """Run upstream latent precompute (Mimi encoding) and return the latents manifest path."""
    modules.train_utils.ensure_train_latents(train_args, mimi, device, 0, 1)
    return train_args.data.train_jsonl


def clone_fork(destination: Path, pin: str = FORK_PIN) -> Path:
    """Bootstrap helper: clone the pinned fork (used by venue scripts, not tests)."""
    destination = Path(destination)
    if not (destination / ".git").exists():
        subprocess.run(
            ["git", "clone", FORK_REPO, str(destination)], check=True,
        )
    subprocess.run(["git", "-C", str(destination), "checkout", pin], check=True)
    return destination
