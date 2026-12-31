"""Typed, validated training run configuration — backend-as-config.

User directive 2026-12-24: training backend is merely config. Apple MPS is
the proof checker (the "static compiler"): a run configuration is validated
at small scale on MPS, and the same configuration then runs on CUDA (Kaggle,
cloud) by swapping only the backend section. Cloud tier is for actual
training; nothing about the training semantics may change with the backend.

Design:

- ``InvariantTraining`` holds everything that defines the training semantics:
  preset, steps, seed, learning-rate policy, manifest, sample sentences,
  checkpoint cadence. These are identical across backends by construction.
- ``BackendResources`` holds per-backend resource knobs that provably do not
  change semantics (batch size changes the optimization trajectory in
  principle, so the effective batch is pinned invariant and per-backend
  micro-batch/accumulation pairs are validated to multiply to it).
- ``RunConfig.validate_config`` enforces the legality lattice: dtype policy
  per device, memory-proven micro-batch ceilings per backend (the memory
  playbook's measured points), effective-batch consistency, preset-specific
  requirements.
- ``invariant_hash`` is the cross-backend proof artifact: the MPS validation
  run and the CUDA training run carry the same hash, so a venue artifact can
  be tied to the local proof that validated its semantics.
- ``to_pilot_argv`` renders the configuration into ``training.pilot`` argv —
  the pilot module remains the single execution path on every venue.
"""

from __future__ import annotations

import hashlib
import json
from typing import Literal

from pydantic import BaseModel, Field, model_validator

DeviceKind = Literal["mps", "cuda", "cpu"]
DtypeKind = Literal["fp32", "fp16", "bf16"]
PresetKind = Literal["pilot", "es-finetune", "fr-finetune", "de-finetune", "ko-finetune"]

# Memory-proven micro-batch ceilings, per backend, from
# docs/research/2026-12-23-memory-efficient-training-playbook.md and the
# measured M4 Air runs (fp32 batch-2 trains; batch-8 fp32 thrashes >30GB;
# bf16 micro-batch 4 is the playbook's recommended ceiling point).
# cpu entries exist only for the tiny-backend smoke, never for pocket.
BATCH_CEILINGS: dict[tuple[DeviceKind, DtypeKind], int] = {
    # 2026-12-24 measurement corrected the playbook's estimate: bf16 batch-4
    # OOMs on the 24GB Air at 28.26GB allocated (12s clips, activation memory
    # quadratic in sequence length dominates) — the ceiling is 2 for both
    # dtypes, matching the proven fp32 batch-2 training point. The effective
    # batch stays invariant; accumulation absorbs the difference.
    ("mps", "fp32"): 2,
    ("mps", "bf16"): 2,
    ("mps", "fp16"): 2,
    ("cuda", "fp32"): 8,   # T4-class measured point in pocket.py
    ("cuda", "bf16"): 16,  # L4-class; T4 bf16 is ~4x slower, policy prefers fp32 there
    ("cuda", "fp16"): 8,   # T4-class: dtypesel picks fp16 with a GradScaler at cc < 8.0
    ("cpu", "fp32"): 1,
}

# fp16 was rejected project-wide (playbook row 14: underflow risk, bf16 strictly
# better). Revised 2026-12-25: the rejection predates the GradScaler wiring
# (commit 9106beb), which is exactly the underflow mitigation, and fp32 batch-2
# is measured OOM on real-scale data (13.2 GiB in attention activations, run
# es-mps-scaleup-v1 attempt 658). Half-precision activations are the only
# in-stack lever that lifts the memory ceiling; bf16 is numerically fine but
# measured 2.7x slower steps on MPS (fallback ops), so fp16+GradScaler is the
# allowed half-precision path.
#
# Revised 2026-12-28: fp16 on CUDA is allowed, because it was never actually
# rejected there on its merits. The old note claimed "bf16 is strictly better
# on cuda (Ampere+ has native bf16)", which is true for Ampere and later and
# irrelevant for the T4, which has no native bf16 and where bf16 measured
# about 4x slower than fp16. training/dtypesel.py has always selected fp16
# with a GradScaler for compute capability below 8.0, so a T4 run could not
# be expressed in a config at all, and the T4 is the free-cloud venue.
ALLOWED_DTYPES: dict[DeviceKind, tuple[DtypeKind, ...]] = {
    "mps": ("fp32", "bf16", "fp16"),
    "cuda": ("fp32", "bf16", "fp16"),
    "cpu": ("fp32",),
}


class InvariantTraining(BaseModel):
    """Training semantics — identical on every backend by construction."""

    preset: PresetKind
    steps: int = Field(gt=0)
    seed: int = 1234
    lr: float = Field(default=3e-4, gt=0)
    manifest: str
    sample_sentences_file: str | None = None
    ckpt_every: int = Field(default=25, gt=0)
    keep_checkpoints: int = Field(default=2, gt=0)
    effective_batch: int = Field(default=64, gt=0)
    flow_batch_multiplier: int = Field(default=4, gt=0)

    @model_validator(mode="after")
    def preset_requirements(self):
        if self.preset.endswith("-finetune") and not self.sample_sentences_file:
            raise ValueError(f"{self.preset} requires sample_sentences_file (in-run ear-check)")
        return self


class BackendResources(BaseModel):
    """Per-backend resource knobs. Validated so the semantics stay invariant."""

    device: DeviceKind
    dtype: DtypeKind
    micro_batch: int = Field(gt=0)
    grad_accum_steps: int = Field(gt=0)
    max_seconds: float | None = None
    artifact_dir: str


class RunConfig(BaseModel):
    """A complete training run: invariant semantics plus backend table."""

    name: str
    invariant: InvariantTraining
    backends: dict[str, BackendResources]

    @model_validator(mode="after")
    def validate_config(self):
        eff = self.invariant.effective_batch
        for label, backend in self.backends.items():
            if backend.dtype not in ALLOWED_DTYPES[backend.device]:
                raise ValueError(
                    f"backend {label}: dtype {backend.dtype} not allowed on {backend.device} "
                    f"(allowed: {ALLOWED_DTYPES[backend.device]}; see ALLOWED_DTYPES)"
                )
            ceiling = BATCH_CEILINGS.get((backend.device, backend.dtype))
            if ceiling is not None and backend.micro_batch > ceiling:
                raise ValueError(
                    f"backend {label}: micro_batch {backend.micro_batch} exceeds the memory-proven "
                    f"ceiling {ceiling} for {backend.device}/{backend.dtype} "
                    f"(memory playbook measured points)"
                )
            if backend.micro_batch * backend.grad_accum_steps != eff:
                raise ValueError(
                    f"backend {label}: micro_batch x grad_accum = "
                    f"{backend.micro_batch * backend.grad_accum_steps} != effective_batch {eff}; "
                    f"the effective batch is invariant, per-backend micro/accum pairs must multiply to it"
                )
        return self

    def invariant_hash(self) -> str:
        """Hash of the semantics only — the cross-backend proof tie. A venue
        artifact carrying this hash is tied to the MPS proof that validated
        the same semantics."""
        canonical = json.dumps(self.invariant.model_dump(), sort_keys=True)
        return hashlib.sha256(canonical.encode()).hexdigest()[:16]

    def to_pilot_argv(self, backend_label: str) -> list[str]:
        """Render one backend into training.pilot argv — the single execution
        path on every venue."""
        backend = self.backends[backend_label]
        inv = self.invariant
        argv = [
            "--device", backend.device,
            "--dtype", backend.dtype,
            "--steps", str(inv.steps),
            "--seed", str(inv.seed),
            "--lr", str(inv.lr),
            "--train-preset", inv.preset,
            "--manifest", inv.manifest,
            "--batch-size", str(backend.micro_batch),
            "--grad-accum-steps", str(backend.grad_accum_steps),
            "--ckpt-every", str(inv.ckpt_every),
            "--keep", str(inv.keep_checkpoints),
            "--model-backend", "pocket",
            "--artifact-dir", backend.artifact_dir,
        ]
        argv += ["--invariant-hash", self.invariant_hash()]
        if inv.sample_sentences_file:
            argv += ["--sample-sentences-file", inv.sample_sentences_file]
        if backend.max_seconds is not None:
            argv += ["--max-seconds", str(backend.max_seconds)]
        if backend.device == "cpu":
            argv.append("--allow-cpu")
        return argv

    @classmethod
    def from_json(cls, path: str) -> "RunConfig":
        return cls.model_validate(json.loads(open(path).read()))

    def to_json(self, path: str):
        with open(path, "w") as f:
            json.dump(self.model_dump(), f, indent=2)
            f.write("\n")


def main(argv: list[str] | None = None):
    """CLI: validate a config and print the resolved plan per backend.

    ``python -m training.runconfig CONFIG.json [--backend mps]`` — prints the
    invariant hash and, per backend (or the selected one), the pilot argv.
    Nothing trains here; this is the proof-check surface."""
    import argparse
    ap = argparse.ArgumentParser(prog="python -m training.runconfig")
    ap.add_argument("config")
    ap.add_argument("--backend", default=None)
    args = ap.parse_args(argv)

    cfg = RunConfig.from_json(args.config)
    print(f"config '{cfg.name}' valid; invariant hash {cfg.invariant_hash()}")
    labels = [args.backend] if args.backend else sorted(cfg.backends)
    for label in labels:
        argv_rendered = cfg.to_pilot_argv(label)
        print(f"\n[{label}] python -m training.pilot \\")
        print(" \\\n  ".join(argv_rendered))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
