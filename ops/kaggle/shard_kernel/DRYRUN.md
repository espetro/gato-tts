# Kaggle shard-build kernel (MLS Spanish proof)

Assembly for the CPU shard-build kernel (`joqsocjoq/tiny-tts-shard-build-es`).
Packaging only: pushing is a manual, user-confirmed step (autonomy policy).

- `assemble.py` — builds the kernel directory from the template + the current
  `training/shardprep.py`. `--dry-run` prints the exact kernel without writing.
- `kernel_template.py` — the kernel script; edit here, not in `build/`.
- `build/` — generated kernel (kernel.py + kernel-metadata.json), committed so
  the exact pushed bytes are reviewable. Regenerate after any shardprep change.
- `tests/` — assembly contract tests. Run:
  `.venv/bin/pytest ops/kaggle/shard_kernel/tests -q`

Kernel behavior: CPU-only (no GPU/TPU shape), internet on, no dataset inputs.
Downloads MLS Spanish opus (14 GB, anonymous HTTPS, CC-BY-4.0), two-pass
streams it into a seeded 320-clip shard + provenance sidecar under
`/kaggle/working/shard`, writes `/kaggle/working/run_summary.json`, and emits
coarse `MARK {...}` JSON lines for the poller
(docs/research/2026-12-22-kaggle-plumbing.md). Expected wall time 30–45 min,
dominated by the download.

The builder is chosen by corpus size (`assemble.builder_for`): the German
kernel (`build-de/`) uses the reservoir builder, which streams the ~29 GB
corpus from the HTTP response and samples the shard while it passes, because
that corpus does not fit the 21.0 GB kernel disk. Spanish, French and Korean
use the download builder above. See
docs/research/2026-12-22-shard-reservoir-de.md.

Push (manual, after user confirmation):

```sh
cd ops/kaggle/shard_kernel/build && set -a && . ../../../.env && set +a && \
  unset KAGGLE_KEY && kaggle kernels push -p .
```

Poll and download:

```sh
. .env  # never print; the CLI reads KAGGLE_USERNAME/KAGGLE_KEY
kaggle kernels status tiny-tts-shard-build-es
kaggle kernels output joqsocjoq/tiny-tts-shard-build-es -p ops/kaggle/shard_kernel/out
```

Success criteria: `MARK {"step": "done", ...}` in the log, run_summary.json
with `clips: 320`, durations within [1.0, 12.0], `license: CC-BY-4.0` in
`shard_manifest.provenance.json`.
