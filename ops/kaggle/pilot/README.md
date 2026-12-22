# Kaggle pilot kernel

Assembly for the measured training-pilot kernel (`joqsocjoq/tiny-tts-training-pilot`).
Packaging only: pushing is a manual, user-confirmed step (autonomy policy).

- `assemble.py` — builds the kernel directory from the template + the current
  `training/` modules. `--dry-run` prints the exact kernel without writing.
- `kernel_template.py` — the kernel script; edit here, not in `build/`.
- `build/` — generated kernel (kernel.py + kernel-metadata.json), committed so
  the exact pushed bytes are reviewable. Regenerate after any training/ change.
- `DRYRUN.md` — exact contents summary, push command, poll/download commands.
- `tests/` — assembly contract tests (metadata, embedded sources, rendered
  kernel invariants). Run: `.venv/bin/pytest ops/kaggle/pilot/tests -q`

See `docs/training-pilot.md` for the pilot module contract and
`docs/research/2026-12-22-kaggle-plumbing.md` for the measured Kaggle facts
(stdout is a JSONL log stream; measurements go to files under /kaggle/working).
