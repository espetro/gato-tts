# Training pilot module contract

2026-12-22. `training/pilot.py` is the measured training pilot referenced by
`ops/hf_jobs/pilot/submit.py` and the Kaggle/Colab notebooks. It exists to
measure the venue, not to train: steps/s, peak VRAM, data throughput,
checkpoint write time, and a kill-and-resume drill. Companion decision record:
`docs/decisions.md` (2026-12-22 entries).

## Running it

```bash
python -m training.pilot --steps 100 --kill-resume-drill
```

Exit codes: 0 completed (or `--dry-run`), 2 GPU assertion failed at step 0,
3 wall-clock budget exhausted (checkpoint written first), 1 any other failure.
`--dry-run` prints the resolved plan (command, kill step, dtype decision,
artifact dir, GPU assertion verdict) and trains nothing; use it to validate a
venue before spending quota.

## Contract for notebook and job embedding

The same code runs in all three venues with zero interactive input:

- **Kaggle batch (reference)**: a notebook cell runs
  `!python -m training.pilot --steps 100 --kill-resume-drill` (or `%run -m
  training.pilot ...`); the batch bundle under the working directory is the
  artifact. Set the artifact dir with an os.environ line before the cell.
- **Colab (supervised second)**: same argv in one cell. Copy the artifact
  directory off the ephemeral runtime disk before the last cell ends, per the
  keep-alive analysis (`docs/research/2026-12-22-session-keepalive.md`).
- **HF Jobs (paid overflow)**: argv form; `ops/hf_jobs/pilot/submit.py` prints
  the full `hf jobs run` command including `PILOT_ARTIFACT_DIR` pointing at a
  mounted volume.

Configuration is argv plus environment only. `PILOT_ARTIFACT_DIR` (or
`--artifact-dir`) names the artifact directory; everything the pilot writes
lives under it: `train_log.jsonl` (one JSON record per step plus checkpoint,
kill, resume and drill events), `pilot_report.json` (summary: environment,
dtype decision, median s/step, peak VRAM, rows/s, checkpoint write times,
drill continuity), and `checkpoints/` (rolling, last 2).

## Hard guarantees

- **GPU assertion at step 0**: hard exit 2 unless `torch.cuda.is_available()`
  and `nvidia-smi` are both present. Silent CPU fallback is a documented
  failure mode; `--allow-cpu` exists only for the local Apple Silicon smoke
  and prints a loud warning. CPU smoke policy: tiny model, seconds.
- **dtype by compute capability, never `is_bf16_supported()`**: cc >= 8.0 is
  bf16 without a scaler; cc < 8.0 (T4 is 7.5) is fp16 with `GradScaler`. The
  capability tuple decides because bf16 *works* on T4 but is about 4x slower.
  The choice is asserted and logged at startup and stored in every checkpoint
  and the report.
- **Atomic full-state checkpoints** every `--ckpt-every` steps (default 25,
  plus the final step): weights, optimizer, scaler, torch/python/numpy/CUDA
  RNG, step, sampler position, config hash, git revision. Writes go to a tmp
  file plus `os.replace` in the same directory; only the newest `--keep` (2)
  checkpoints survive. Resume is automatic from the newest complete
  checkpoint; stray tmp files are never loaded.
- **Kill-and-resume drill** (`--kill-resume-drill`): at `int(0.4 * steps)` the
  run writes a checkpoint, snapshots param/RNG/sampler hashes, tears down all
  state, rebuilds from disk alone, and verifies the reloaded checkpoint
  bitwise against the snapshot. Deviations are reported in `pilot_report.json`
  under `drill.continuity`, never hidden. Bitwise equality is expected on CPU;
  on CUDA it additionally requires deterministic kernels, so treat a GPU
  mismatch as a report item to investigate, not an automatic bug.
- **Single GPU only, no DDP.** `CUDA_VISIBLE_DEVICES` is honored through
  torch; more than one visible device is not an error but only device 0 is
  used.

## What is real and what is stubbed

Real: the entire operational envelope — environment probe, GPU assertion,
dtype policy, AMP+GradScaler path, optimizer/step loop, per-step structured
logging, atomic rolling checkpoints, automatic resume, the kill drill with
bitwise continuity verification, wall-clock budget, exit codes, artifact
layout. All of it runs and is tested locally
(`.venv/bin/pytest training/tests -q`, 17 tests, seconds).

Stubbed: the model and the data. `training/tinymodel.py` is a tiny
text-conditioned flow-matching transformer (plain `torch.nn`) on synthetic
random batches with a resumable sampler position. It exercises the same
plumbing shape as the real trainer but says nothing about audio quality.
The real Pocket-TTS model and dataloader arrive with the upstream fork
integration; this module is the venue ruler they will be dropped into.

## Upstream reference and torch policy

Upstream training base: `kyutai-labs/pocket-tts`, pinned at commit
`796abfa0037a4172e9334566b3cfbf6df8eec240` (main as of 2026-12-18); LICENSE
file (MIT) verified present at that commit. The stack document rules "separate
pinned upstream forks rather than copying them blindly", so neither a vendored
copy nor a uv git dependency is installed here: the fork is cloned at the
pinned commit during remote-venue bootstrap (Kaggle/Colab/HF Jobs setup), not
in this repo or venv. `torch` is intentionally not a declared dependency of
any project package: venues install CUDA torch from their image, and this Mac
carries a CPU-only torch in `.venv` for the smoke tests. Do not install CUDA
torch on this machine.
