# Agent guide: tiny-tts

## Ground truth documents

Before changing direction, read the three companion documents in `~/Documents/`: `tiny-tts-adversarial-report.md` (research), `tiny-tts-stack.md` (stack decisions), `tiny-tts-iteration-plan.md` (milestone gates). This repo implements them; it does not re-decide them. If a decision in those documents turns out wrong, record the evidence in `docs/decisions.md` and update the companion document in the same change.

## Commands

```bash
uv venv .venv --python 3.13 && uv pip install -e '.[dev,train]'   # environment (3.13: moshi pins torch<2.10, whose compile needs <3.14; also the Kaggle interpreter)
.venv/bin/pytest eval/tests -q                # smoke tests, seconds, no GPU
.venv/bin/ttseval suite list                  # inspect suites
```

Never use pip directly; use uv.

## Hard rules

1. **Nothing grades itself.** Eval results come only from the harness path (`eval/ttseval`). An agent may propose experiments and may read the results database, but may not write scores it computed outside the harness.
2. **Provenance before use.** Any corpus, pretrained artifact, or voice enters `docs/provenance-register.md` with its license text reviewed before it touches training. `research-only` rows never enter a shipping training chain.
3. **Paid compute is gated.** HF Jobs scripts print commands and cost ceilings; submission requires explicit user confirmation.
4. **Normalization is versioned.** `eval/ttseval/score.py` normalization changes only with a migration note in `docs/`, because they invalidate cross-time comparisons.
5. **Suite integrity.** Hard-text suites are append-mostly. Removing or editing an utterance invalidates historical comparisons for that id; prefer adding new ids.
6. The Mac is orchestration-first, but trial-and-error and proof-scale training run locally on Apple Silicon MPS (user directive 2026-12-23): `python -m training.pilot --device mps` resolves the accelerator, fp32 batch-2 trains at ~1.6 s/step (M4 Air). Scale-up and venue-comparable runs still belong on Kaggle. Mind the thermal envelope: the Air has no fan, so sustained training throttles; batch and duration choices live in docs/research/2026-12-23-memory-efficient-training-playbook.md. CPU smoke tests stay tiny. Pin note (2026-12-24): `torchaudio` must match torch exactly (2.9.1 for torch 2.9.1) — uv resolves the latest torchaudio otherwise, and its abi3 binary fails to load; pin when installing speechbrain or other torchaudio dependents.
7. **Eval independence.** `eval/ttseval` is the project-owned model-development harness. `assay` is a separate machine-wide effort; copy useful measurement discipline from it, but do not make tiny-tts evaluation depend on assay or turn `ttseval` into a general eval substrate.

## Milestone position

Current: M0 (harness and baselines). The baseline matrix (Kitten Pico/Nano, Phonon 31m, Pocket TTS, Piper) is not yet run; synthesizer adapters beyond piper are not yet written. Next planned work: piper baseline run end-to-end on one language, then Kitten and Phonon adapters, then the remote pilot in `ops/hf_jobs/pilot/`.

M1 first slice landed 2026-12-22: `runtime/` holds the WASM worker runtime (pnpm, onnxruntime-web), C ABI scaffold and parity tooling; results and blockers in `docs/research/2026-12-22-m1-runtime-slice.md`. Browser G2P prototype (text input in the worker, 90% exact on hardtext-en, no BART): `docs/research/2026-12-22-m1-g2p.md`. Runtime tests: `cd runtime/web && pnpm test` and `.venv/bin/pytest eval/tests/test_runtime_m1.py`.
