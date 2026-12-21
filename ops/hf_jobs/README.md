# HF Jobs operations

Primary unattended compute path. Prices and tier assignments live in `~/Documents/tiny-tts-stack.md` (section Remote compute); this directory holds the job definitions and submission scripts.

## Rules of engagement (from the stack document)

- Every job has an explicit timeout.
- Every training job writes checkpoints and metrics to remote storage, never only to the ephemeral job disk.
- No long run starts before a 100-step pilot has measured steps/s, VRAM, data throughput and expected cost.
- Every job appends a cost record to the experiment database (`eval/db/results.jsonl` or its remote mirror).
- Checkpoints are pruned remotely; only milestone artifacts are promoted to immutable storage.
- Launching a paid job requires explicit user confirmation. Scripts here prepare and price jobs; they do not auto-submit.

## Layout

- `pilot/` — the 100-step measured pilot: training smoke on `a10g-small` or `l4x1` with checkpoint kill-and-resume drill.
- `data_prep/` — latent precompute and alignment jobs, resumable by shard.
- `train/` — full training job definitions, one per experiment, named by date and hypothesis.
