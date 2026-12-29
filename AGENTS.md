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

## QAT and quantization (measured, 2026-12-24)

Evidence: `docs/research/2026-12-24-qat-from-scratch-spike-results.md`, code `training/qat_spike.py`, project note `.agents/notes/2026-12-24-qat-spike-findings.md`. Cross-project procedure: the `qat-spike` skill.

- **No fp warmup phase is needed for int4 QAT.** From-scratch fake-quant matches a 20% warmup within seed noise (held-out 0.1369 +/- 0.0045 vs 0.1494 +/- 0.0041, 3 seeds). This withdraws the earlier literature-based warmup recommendation in `docs/research/2026-12-23-qat-first-training-assessment.md`.
- **The keep-list is the load-bearing decision, not the schedule.** Protect the input projection, the final output head, and the adaLN modulation path in full precision; quantize the transformer/MLP bodies. Quantizing the modulation path as well costs ~58% more held-out loss. TerDiT's RMSNorm remedy does not rescue it and does not transfer to our flow head.
- **Keep Muon under QAT.** Update norms are stable (2.607 fp vs 2.662 int4) and Muon beats AdamW under int4 (held-out 0.141 vs 0.232).
- The fake-quant grid must match `training/sizecheck.py` byte-for-byte (symmetric per-output-row int4, fp16 scale). Pack parity is a blocking unit test, not a nice-to-have.
- Scope is bounded: this was measured on the flow head alone with a synthetic teacher, so it does not establish backbone behavior, speech quality, or a size-scaling conclusion. Quality claims still come only from `eval/ttseval`.
- **Gate 0 is still open:** no trained int4 checkpoint exists, so the actual PTQ tax is unmeasured. If int4 PTQ on a real checkpoint is near-lossless, the whole QAT question closes.

## Milestone position

Current: M0 (harness and baselines). The baseline matrix (Kitten Pico/Nano, Phonon 31m, Pocket TTS, Piper) is not yet run; synthesizer adapters beyond piper are not yet written. Next planned work: piper baseline run end-to-end on one language, then Kitten and Phonon adapters, then the remote pilot in `ops/hf_jobs/pilot/`.

M1 first slice landed 2026-12-22: `runtime/` holds the WASM worker runtime (pnpm, onnxruntime-web), C ABI scaffold and parity tooling; results and blockers in `docs/research/2026-12-22-m1-runtime-slice.md`. Browser G2P prototype (text input in the worker, 90% exact on hardtext-en, no BART): `docs/research/2026-12-22-m1-g2p.md`. Runtime tests: `cd runtime/web && pnpm test` and `.venv/bin/pytest eval/tests/test_runtime_m1.py`.

## Public listener feedback app

`ops/feedback` is the self-contained Cloudflare Workers, Static Assets and D1 app for localized public listener feedback. It is a discovery and recruitment instrument, not the shipping gate. Do not feed its self-selected responses directly into release decisions.

Useful commands: `cd ops/feedback && pnpm dev`, `pnpm test`, `pnpm typecheck` and `pnpm deploy:dry`. The browser synthesis runtime is copied from `ops/hf_space` by `pnpm sync:runtime`; edit the source files there, not `public/vendor`.

The fixed clips in `ops/feedback/public/clips` are immutable feedback assets with hashes and model revisions in `manifest.json`. Regenerate them only when intentionally changing the instrument, using `ops/feedback/scripts/generate_clips.py` against a local `ops/hf_space` static server.

## Training glue

- When our code replaces a loop from the pinned fork, diff it against upstream's loop line by line. Upstream splits responsibilities between objects and the loop (the optimizer has no lr until the loop writes it).
- If two runs with different settings give identical results, assume the setting is not connected and read it back from the checkpoint before drawing a conclusion.
- No long run starts without `val_rel_err` or the conditioning probe logged from step 0, and without checking the lr in the first log line.
- Metal driver memory grows during training and `torch.mps.empty_cache()` does not return it (30 GiB after 1081 steps with 5.4 GiB live, on a 24 GB Mac). Watch `driver_gb` in the step log, not `peak_vram_mb`, and keep `--mps-restart-gb` set on any MPS run longer than a few hundred steps.
- Resuming must cost the same at step 9,000 as at step 100. Time a resume late in the run before starting anything that restarts itself, and check that the resumed batches equal the uninterrupted ones (`training/tests/test_loader_resume.py`).
