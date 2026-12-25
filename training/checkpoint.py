"""Interruption-safe atomic checkpoints.

Every checkpoint is a full training state: model weights, optimizer,
grad scaler, all RNG states, step, sampler position, config hash and git
revision. Writes go to a temporary file in the same directory followed by
``os.replace`` (atomic on POSIX), so a crash mid-write can never leave a
truncated newest checkpoint behind. Only the newest ``keep`` checkpoints
are retained; pruning happens after the new checkpoint is durable.

The payload is ours (written by this module), so ``torch.load`` uses
``weights_only=False`` explicitly; never load a checkpoint from an
untrusted source with that setting.
"""

from __future__ import annotations

import hashlib
import json
import os
import time
from pathlib import Path
from typing import Any

CHECKPOINT_PREFIX = "ckpt_step_"
CHECKPOINT_SUFFIX = ".pt"
META_SUFFIX = ".meta.json"


def config_hash(config: dict[str, Any]) -> str:
    """Stable short hash of a JSON-serializable config dict."""
    blob = json.dumps(config, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(blob).hexdigest()[:16]


def save_checkpoint(
    checkpoint_dir: os.PathLike | str,
    step: int,
    payload: dict[str, Any],
    keep: int = 2,
) -> tuple[Path, float]:
    """Atomically write a checkpoint, prune old ones, return (path, write_seconds)."""
    checkpoint_dir = Path(checkpoint_dir)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    final = checkpoint_dir / f"{CHECKPOINT_PREFIX}{step:08d}{CHECKPOINT_SUFFIX}"
    tmp = checkpoint_dir / f".{final.name}.{os.getpid()}.tmp"
    start = time.perf_counter()
    with open(tmp, "wb") as handle:
        import torch

        torch.save(payload, handle)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(tmp, final)
    meta = {
        "step": step,
        "saved_at_unix": time.time(),
        "config_hash": payload.get("config_hash"),
        "git_revision": payload.get("git_revision"),
    }
    tmp_meta = checkpoint_dir / f".{final.name}{META_SUFFIX}.{os.getpid()}.tmp"
    tmp_meta.write_text(json.dumps(meta, indent=2) + "\n")
    os.replace(tmp_meta, checkpoint_dir / f"{final.name}{META_SUFFIX}")
    write_s = time.perf_counter() - start
    _prune(checkpoint_dir, keep)
    return final, write_s


def latest_checkpoint(checkpoint_dir: os.PathLike | str) -> Path | None:
    """Newest complete checkpoint, or None. Ignores stray tmp files."""
    checkpoint_dir = Path(checkpoint_dir)
    if not checkpoint_dir.is_dir():
        return None
    candidates = sorted(checkpoint_dir.glob(f"{CHECKPOINT_PREFIX}*{CHECKPOINT_SUFFIX}"))
    return candidates[-1] if candidates else None


def load_checkpoint(path: os.PathLike | str) -> dict[str, Any]:
    import torch

    payload = torch.load(path, map_location="cpu", weights_only=False)
    required = {"step", "model", "optimizer", "sampler", "config_hash"}
    missing = required - set(payload)
    if missing:
        raise ValueError(f"checkpoint {path} is missing keys: {sorted(missing)}")
    return payload


def drop_restart_checkpoints(checkpoint_dir: Path, every: int, newest: int) -> None:
    """Delete superseded off-cadence checkpoints. A memory restart writes one
    about every 100 steps; counted against ``keep`` they push out the regular
    checkpoints that evaluation picks from."""
    for path in checkpoint_dir.glob(f"{CHECKPOINT_PREFIX}*{CHECKPOINT_SUFFIX}"):
        step = int(path.name[len(CHECKPOINT_PREFIX) : -len(CHECKPOINT_SUFFIX)])
        if step % every and step < newest:
            path.unlink()
            path.with_name(f"{path.name}{META_SUFFIX}").unlink(missing_ok=True)


def _prune(checkpoint_dir: Path, keep: int) -> None:
    checkpoints = sorted(checkpoint_dir.glob(f"{CHECKPOINT_PREFIX}*{CHECKPOINT_SUFFIX}"))
    for stale in checkpoints[:-keep] if keep > 0 else checkpoints:
        stale.unlink()
        meta = checkpoint_dir / f"{stale.name}{META_SUFFIX}"
        if meta.exists():
            meta.unlink()
