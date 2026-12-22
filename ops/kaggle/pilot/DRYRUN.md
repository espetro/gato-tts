# Kaggle training-pilot kernel: dry run

Generated 2026-12-22 by `ops/kaggle/pilot/assemble.py`. Packaging only — nothing
has been pushed. The coordinator triggers the push after user confirmation.

## Contents (exact, committed next to this file)

- `build/kernel.py` — the complete kernel script (62,534 bytes, sha256 prefix
  `fbbb9f80062c1719`). Self-contained: embeds the tiny-tts training modules and
  bootstraps everything else (pinned fork, deps, shard, pilot run) on the box.
- `build/kernel-metadata.json` — `id: joqsocjoq/tiny-tts-training-pilot`,
  script kernel, private, GPU T4 (`machine_shape: NvidiaTeslaT4`),
  internet enabled.

The kernel flow: assert GPU (re-catches the silently-dropped `machine_shape`)
→ install fork deps → clone + verify the pinned fork
(`796abfa0037a4172e9334566b3cfbf6df8eec240`, MIT LICENSE checked) → overlay the
embedded training modules → build the LibriSpeech dev-clean shard (320 clips)
→ run `python -m training.pilot --model-backend pocket --steps 100
--kill-resume-drill --batch-size 8 --max-seconds 2100` (fp16 + GradScaler per
compute-capability policy on the T4) → copy `train_log.jsonl`,
`pilot_report.json`, checkpoints, shard manifest and `run_summary.json` into
`/kaggle/working`. Per the plumbing doc, stdout carries only coarse
`PILOT-KERNEL {...}` markers; every measurement is a file.

Wall budget: < 45 min GPU total including setup (`--max-seconds 2100` backstops
the training leg at 35 min, checkpointing before exit).

## Push command (prepared, NOT executed)

```bash
cd /Users/josocjoq/Documents/prjcts/_own/tiny-tts/ops/kaggle/pilot/build && set -a && . /Users/josocjoq/Documents/prjcts/_own/tiny-tts/.env && set +a && unset KAGGLE_KEY && kaggle kernels push -p .
```

Then poll and download, per the verified sequence in
`docs/research/2026-12-22-kaggle-plumbing.md`:

```bash
kaggle kernels status joqsocjoq/tiny-tts-training-pilot
kaggle kernels output joqsocjoq/tiny-tts-training-pilot -p out
```

After any edit to `training/` or the template, re-assemble:

```bash
.venv/bin/python ops/kaggle/pilot/assemble.py --out ops/kaggle/pilot/build
```

## License boundary

The kernel downloads the Kyutai English model weights for the Mimi codec
(CC-BY-4.0, research-only per `docs/provenance-register.md`) and LibriSpeech
dev-clean audio (CC-BY-4.0). Pilot output is measurement data only and enters
no shipping chain; Milestone 2 real training stays blocked until the codec
audit resolves (`docs/decisions.md`).
