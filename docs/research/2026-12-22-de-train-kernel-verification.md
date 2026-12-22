# de-train proof kernel: adversarial verification

Date: 2026-12-22. Verifier: independent worker (nothing-grades-itself). Target:
`ops/kaggle/de_train/build/kernel.py` (Kaggle id `tiny-tts-de-train`), the first
kernel to run the reservoir shard builder, queued for the GPU slot after es v4.
Method: byte-freshness, code trace against the pinned fork
(`796abfa0037a4172e9334566b3cfbf6df8eec240`), memory math, and the CPU-runnable
test surface. **Verdict: PUSH-UNBLOCKED.**

## 1. Reservoir path (the never-exercised code)

Traced `build_shard_reservoir` (`training/shardprep.py:978-1130`) against the
29 GB mls-de tarball constraints:

- **Stream, never staged.** `_open_corpus_stream(source)` feeds
  `tarfile.open(mode="r|gz")`; no archive write. Peak disk stays the shard
  (~387 MB of clips at proof size), far under the 21 GB kernel disk. The
  kernel deletes `corpus.tar.gz` after the build (`kernel.py:235`,
  `missing_ok=True`) — harmless on this path since the reservoir never wrote
  one.
- **Memory.** Proof capacity is `limit * RESERVOIR_OVERSAMPLE` = 320 × 4 =
  1280 clips × ~48 KB ≈ 62 MB held, plus the transcript index (476805
  entries, text only, ~0.2 GB measured class) — under 0.3 GB against ≥13 GB
  GPU-shape RAM. Even a much smaller GPU-session RAM is safe. Duration probes
  read one member at a time (`audio = tar.extractfile(member).read()`, then
  `probe_duration`), so no whole-corpus buffering anywhere.
- **Duration filter + balance.** Every audio member is probed; only
  [MIN, MAX] survivors are offered to the reservoir (algorithm R, seeded, full
  pass — no early termination, broken stream raises and writes nothing).
  Balance spends the oversample with a seeded shuffle and per-group cap, with
  `balance_cap_relaxed` recorded in the provenance sidecar rather than a
  silent short shard. Build was measured end-to-end at 612 s for the proof
  shape (`docs/research/2026-12-22-shard-reservoir-de.md`).
- **Pairing.** Transcripts are indexed in memory as the stream passes and
  residents pair at pass end; a transcript coverage failure raises loudly.
- **Policy resolution.** `should_use_reservoir(spec)` triggers on
  `MLS_CORPUS_APPROX_GB["de"] = 29 > 18 GB` threshold — the embedded module
  decides at runtime, so the pushed kernel cannot disagree with the module it
  carries. Covered by `test_the_shard_builder_follows_the_corpus_policy`.

## 2. Embedded module freshness

Extracted `EMBEDDED_FILES` from the built kernel and byte-compared each
against repo HEAD: `__init__.py`, `pilot.py`, `pocket.py`, `dtypesel.py`,
`checkpoint.py`, `tinymodel.py`, `shardprep.py` — **all 7 MATCH**. No eval
module is embedded (no `score.py` in the bundle), so the v5 flip cannot stale
this kernel. The four named fixes are all present in the embedded bytes
(verified in the matched HEAD sources): the sample-mkdir fix
(`training/pocket.py:593`, `out_dir.mkdir(parents=True, ...)`), the
`config_summary` payload (`training/pocket.py:548-551`), the transcode step
(`kernel.py:255-283`, with a hard `< 300 converted` failure), and config
anchoring (`training/pilot.py:354-362`, model_config anchored at the fork root
because the training subprocess runs cwd=shard-dir).
`test_build_directory_is_fresh[de]` regenerates the build from HEAD and
asserts byte identity — 50/50 assemble tests pass.

## 3. Preset resolution

`--train-preset de-finetune` is in `pilot.py`'s choices; it strips to `de`,
which is in `FINETUNE_LANG_CONFIGS` (`training/pocket.py:171-175`) mapping to
`pocket_tts/config/german.yaml`, and builds via `build_lang_finetune_args`
with `start_from_pretrained=True`, `reset_text_embedding=False` — correct
same-language semantics (released German tokenizer reused; reset belongs to
the ko cross-language path only). `german.yaml` at the pin carries
`weights_path_without_voice_cloning`, so the kernel's gated-weights mirror
rewrite (`kernel.py:173-194`) applies to it; HF is tokenless on Kaggle and
this rewrite is what lets the Mimi codec and the warm-started FlowLM resolve.

## 4. Execution trace

`main()` (kernel.py:354-373): gpu check → deps (incl. `mutagen`, which
`probe_duration` needs) → fork clone+pin+license+overlay → shard build →
transcode → align → finetune overlay → training → publish. The cwd traps that
killed es v1-v3 are all covered: align and training run `cwd=SHARD_DIR` with
`PYTHONPATH=<fork>` (manifest clip paths are relative; `kernel.py:286-324`),
model_config is anchored absolute at the fork, and the earcheck sentences
file is written before training starts (ordering in `main()` is correct:
overlay precedes `run_training`). Earcheck sentences are real hardtext-de
utterances (numbers/dates/abbreviations, `kernel.py:50-54`; enforced by
`test_earcheck_sentences_come_from_hardtext_suite[de]`).

CPU-runnable surface: 88 passed, 1 skipped across
`test_shardprep{,_balance,_reservoir}, test_pocket_glue, test_pilot`
(36 s), plus the 50 assemble tests.

## 5. Exit and artifact paths

- **Training failure or budget exit (code 3):** `publish_artifacts` still runs
  — `train_log.jsonl`, `pilot_report.json`, `model.safetensors`, `samples/`,
  both shard manifests, and `run_summary.json` (with `exit_code`) all land in
  `/kaggle/working`; the process returns 0 if `de_out/` exists so Kaggle does
  not ERROR a resumable run.
- **Shard/align/bootstrap failure:** `SystemExit` propagates (Kaggle ERROR),
  but every stage marker precedes it in `bootstrap.log`, which lives directly
  in `/kaggle/working` and is harvested with the bundle — the coordinator can
  diagnose without a slot re-run.
- **Harvest completeness for eval:** `ops/evaluate_es_train.sh
  ops/kaggle/de_train/out/model.safetensors de` needs weights (published),
  `samples/*.wav` (published), and `earcheck_sentences.txt` — written
  directly to `/kaggle/working` (`kernel.py:248`), so it is in the bundle.
  The script's `de → german` pocket mapping exists.

## 6. Residual risks (accepted, not blocking)

- GPU-shape RAM is unmeasured on Kaggle; the proof reservoir needs ~0.3 GB,
  so this only matters for the future scale-up de kernel (~1.7 GB), not this
  push.
- The 29 GB stream pass at 18 MB/s planning bandwidth is ~27 min; the es
  proof measured ~57 MB/s, so it should be faster, and a mid-pass break fails
  loudly with a rerun instruction rather than a corrupt shard.
- `run_summary.json` only exists when training was reached; pre-training
  failures are diagnosed from `bootstrap.log` + Kaggle ERROR state.

**PUSH-UNBLOCKED.** No code changes were needed; nothing was regenerated.
