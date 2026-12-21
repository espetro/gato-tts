# tiny-tts

Sub-10MB multilingual TTS: research, training, evaluation and deployment. Target languages at launch: en, es, ko, fr, de.

This repository holds the parts the project owns. Training builds on a fork of `kyutai-labs/pocket-tts` (MIT), deployment on a fork of `gradium-ai/xn-ptts` (MIT/Apache-2.0). The reasoning behind every major choice is in the companion documents:

- `~/Documents/tiny-tts-adversarial-report.md` — the research and adversarial analysis
- `~/Documents/tiny-tts-stack.md` — the build/train/deploy/compute stack decision
- `~/Documents/tiny-tts-iteration-plan.md` — milestone gates and fallbacks

## Layout

```
data/             dataset adapters, manifests, filtering (planned)
eval/             the evaluation harness, the verifier of record
  ttseval/          python package: suites, scoring, ASR and synth adapters, matrix runner, experiment db
  tests/            smoke tests, no GPU needed
  db/               append-only results store (gitignored contents)
  runs/             per-run audio, manifests and summaries (gitignored bulk)
ops/hf_jobs/      remote compute job definitions and pricing scripts
configs/          training and export configs (planned)
docs/             provenance register, decision log, model cards
scripts/          small local utilities
```

## Quick start

```bash
uv venv .venv && uv pip install -e '.[dev]'
.venv/bin/pytest eval/tests -q
.venv/bin/ttseval suite list
.venv/bin/ttseval score-wer "reference text" "hypothesis text" --lang en
```

Running an actual baseline matrix needs a synthesizer adapter (piper is the first) and ASR backends. Whisper installs with `.[whisper]`; the independent Qwen3-ASR backend installs with `.[qwen]` and is intended for the remote GPU eval worker rather than this Mac. A gated matrix should use both, for example `--asr whisper:large-v3 --asr qwen:1.7b`. A matrix run writes durable evidence under `eval/runs/<run-id>/` by default: audio, `manifest.jsonl`, `run.json` and `summary.json`. Use `--no-artifacts` only for throwaway smoke runs. Gate a completed run explicitly, for example `.venv/bin/ttseval gate eval/runs/<run-id> --max-mean-error 0.20 --max-category-error 0.30`.

## Rules that matter here

- The harness decides quality. Agents propose experiments; nothing grades itself.
- Every artifact, corpus and voice enters through `docs/provenance-register.md` before use.
- Cost is a first-class metric. Paid remote jobs are never auto-submitted; see `ops/hf_jobs/README.md`.
- The normalization in `eval/ttseval/score.py` is versioned. Changing it invalidates comparisons with past results, so it changes only with a migration note in `docs/`.
