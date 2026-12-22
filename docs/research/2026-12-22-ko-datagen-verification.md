# ko datagen lane: cross-harness verification

Date: 2026-12-22. Verifier: kimi-code (Orca worker, cross-harness per
`docs/autonomy-policy.md` harness-diversity rule — devin authored, this
harness verifies). Scope: `training/ko_datagen.py`,
`ops/kaggle/ko_datagen/` (push-ready build), the CPU proof bundle, and the
provenance chain. Method: adversarial read of every claim in
`2026-12-22-ko-datagen-design.md`, plus execution of the test lane.

**Overall verdict: PASS — the datagen kernel push is not blocked.** Two
findings are reported for the coordinator (one kernel defect, one register
gap) and one accepted risk is restated; none corrupts the shard the kernel
produces.

## 1. Round-trip CER gate — PASS

`simple_cer` (`training/ko_datagen.py:190-218`) normalizes **both** sides
before the Levenshtein: NFKC, then drop everything that is not alphanumeric
(whitespace and punctuation removed, hangul/digits/latin kept). The
comparison at `filter_records` (`training/ko_datagen.py:295-300`) is
`simple_cer(input_transcript, whisper_hypothesis)`, so punctuation/casing
differences between zeroth transcripts and whisper output cannot move the
score. An empty normalized reference returns 1.0 on any hypothesis, so a
garbage-to-empty path fails closed, not open.

ko number-word confound: **not relevant in a harmful direction.** The
reference strings are zeroth train transcripts, which are pre-verbalized
read Korean (design doc section 1) — numbers already spelled in words, so
the "qwen spells digits differently from the text" asymmetry has no digit
material to work on. The residual case (a rare literal digit in a
transcript vs whisper's hangul reading) can only inflate CER and drop a
good clip, which is the safe direction against a 0.30 gate that proof
measured at mean 0.058.

## 2. Speaker diversity — PASS (one accepted risk, restated)

- Ref selection in-kernel: `harvest_zeroth` reservoir-samples
  `WANT_VOICES * 4 = 48` clips in the 3-10 s band from train parts only
  (`ops/kaggle/ko_datagen/build/kernel.py:110-113`,
  `training/ko_datagen.py:459-549`); `refs_to_voices`
  (`training/ko_datagen.py:552-579`) keeps one clip per distinct speaker,
  seeded shuffle, writes the ref bytes out, and stamps
  `source="zeroth-korean:<clip> (CC-BY-4.0)"` per voice.
- Ref length vs teacher requirements: qwen-tts 0.1.1's
  `generate_voice_clone` imposes no minimum ref duration in code
  (`.venv/lib/python3.14/site-packages/qwen_tts/inference/qwen3_tts_model.py:358-443`);
  it requires `ref_text` in ICL mode (x_vector_only_mode=False) and the
  lane supplies the clip's own transcript. The 3-10 s band is the same ref
  shape the measured qwen3-tts lanes used. Adequate.
- Cap math at 320: `balance_cap(320, 0.10) = 32`; 12 voices x 32 = 384 >=
  320, so the cap holds without relaxation if all 12 voices yield kept
  clips (`balance_shard`, `training/ko_datagen.py:308-329`). The kernel
  fails loudly if fewer than 12 ref clips survive
  (`build/kernel.py:116-118`).
- Accepted risk (devin's own `balance_cap_relaxed` note, confirmed real):
  the 48-ref reservoir could contain >= 12 clips but < 12 distinct
  speakers; the `len(refs) >= WANT_VOICES` check passes, `< 12` voices are
  built, and `select_balanced` relaxes the cap to still fill 320. This is
  reported, not silent — `balance_cap_relaxed: true` lands in
  `run_summary.json` and the provenance sidecar, so the coordinator sees it
  on the first run. Mitigation if it fires: raise `WANT_VOICES * 4` or
  re-run (reservoir is seeded, but a re-run against the same bytes with a
  different seed re-samples). Not a blocker.

## 3. Kernel execution audit — PASS with one reported defect

Read `ops/kaggle/ko_datagen/build/kernel.py` end to end, compared against
`ops/kaggle/es_train/build/kernel.py` conventions.

- **dtype: PASS.** `qwen_clone_synthesizer(..., dtype="auto")` resolves to
  bf16 on CUDA / fp32 on CPU (`training/ko_datagen.py:159-164`); fp16 never
  appears. T4 NaN rationale documented at `ko_datagen.py:152-154`.
- **Memory: PASS.** The 10.3 GB tarball is streamed (`_open_corpus_stream`,
  `r|gz` mode). Each audio member is read into RAM transiently, probed, and
  dropped unless it lands in the 48-entry reservoir
  (`training/ko_datagen.py:496-510`); peak RAM is ~one clip plus a few MB
  of transcript index. The archive never touches disk.
- **Assembled build freshness: PASS.** The embedded `__init__.py`,
  `shardprep.py`, `ko_datagen.py` in `build/kernel.py` are byte-identical
  to the committed `training/` sources (verified by AST extraction and
  diff, 2026-12-22).
- **Markers/artifacts: PASS.** KO-DATAGEN stdout markers + bootstrap.log
  mirror the es_train ES-KERNEL pattern; every artifact is a file under
  `/kaggle/working`; `run_summary.json` carries clips, mean CER in shard,
  rtf_estimate, total_s (the design-doc promise).
- **Metadata: PASS.** `kernel-metadata.json`: T4 GPU, internet on, private.
- **Exit codes: PASS.** 0 on success; `SystemExit`/`raise` -> 1 on failure;
  the harvest stage fails loudly on a mid-pass stream break
  (`training/ko_datagen.py:519-522`).
- **DEFECT (reported, not fixed): the wall budget is dead code.**
  `WALL_BUDGET_S = 8 * 3600` (`build/kernel.py:51`) is never read anywhere
  in the kernel — there is no deadline check at stage boundaries or in the
  synthesis loop. A hung harvest or runaway synthesis is stopped only by
  Kaggle's ~12 h cap, not the documented 8 h backstop. The design doc's
  sizing (50-85 min) makes a 8x overrun unlikely, and the autonomy policy's
  2x circuit breaker applies at coordinator level, so this does not block
  the push; but the constant as written is a false promise. Fix needs a
  deadline plumbed into `run_datagen`'s loop — bigger than an
  obviously-correct edit, so reported.
- Minor cosmetic: `compute_type="int8" if device == "cuda" else "int8"`
  (`build/kernel.py:147-148`) is a no-op ternary. Harmless.

## 4. Manifest schema exactness — PASS

`write_datagen_manifest` builds `Clip`s and writes through
`shardprep.write_manifest` itself (`training/ko_datagen.py:343-346`), so the
row schema is exactly `{path, duration, transcript, speaker}` — the same
function every shard kernel uses. Paths are relative `clips/<name>.wav`
(`training/ko_datagen.py:270-273`) and the clips live next to the manifest
under the kernel's `OUT_DIR` ("shard"), which is the same layout as
es_train's `SHARD_DIR`. The es-train cwd lesson is honored downstream:
alignment and training run with `cwd=SHARD_DIR`
(`ops/kaggle/es_train/build/kernel.py:297-321`), so relative `clips/` rows
resolve under the training subprocess cwd; a ko train kernel that copies
this pattern consumes `shard_manifest.jsonl` unchanged. Proof-bundle rows
(`ops/probes/ko-datagen-proof-2026-12-22/out/shard/shard_manifest.jsonl`)
match the doc's table verbatim.

## 5. Tests — PASS (9/9)

`flock /tmp/tsc.lock .venv/bin/pytest training/tests -q -k ko_datagen`:
**9 passed, 118 deselected, 0.96 s**. The 5 assemble tests under
`ops/kaggle/ko_datagen/tests/` also pass (14 total across both paths).

## 6. Licensing / provenance chain — PASS for the sidecar, register gaps noted

- The sidecar is truthful: `shard_manifest.provenance.json` records corpus
  `qwen3-tts-synthetic-ko`, teacher model + Apache-2.0, text source, seed,
  clip counts; per-attempt `datagen_clips.jsonl` records voice, CER, drop
  reason, timings. The proof bundle's sidecar matches the design doc's
  claims exactly (6/6 kept, CERs 0.000-0.148, mean 0.058 — reproduced from
  the artifact, not just the doc).
- Zeroth clone refs inherit the register's zeroth-korean row
  (`docs/provenance-register.md:16`, CC-BY-4.0,
  accepted-with-attribution for shard training); per-voice `source` strings
  carry the attribution into the bundle. Consistent.
- **Missing register rows (noted, not created — coordinator owns the
  register):**
  1. `Qwen/Qwen3-TTS-12Hz-0.6B-Base` — the teacher this kernel loads has
     **no register row**. Only the 1.7B-CustomVoice(+VoiceDesign) row
     (register line 24), the tokenizer row (line 41), and the qwen-tts
     package row (line 42) exist. Hard rule 2 wants the pretrained artifact
     registered with its license reviewed before it touches a training
     chain; the design doc says the license was verified against the HF
     card but the row was never written. The synthetic shard this kernel
     produces is what enters training, so the row must exist before the
     **ko train kernel** push; the datagen push itself only synthesizes.
  2. The `qwen3-tts-synthetic-ko` shard corpus row — the design doc
     already defers this to "when the first real shard lands"; first real
     shard lands exactly when this kernel runs, so create the row from the
     run's provenance sidecar before the train kernel consumes it.

## Verdict

PASS. The lane is sound end to end: normalization-safe CER gate, licensed
and speaker-diverse clone refs, disk/memory-bounded single-pass harvest,
bf16-only dtype, schema-exact relocatable manifest, 9/9 tests, truthful
provenance. Push is gated on nothing in this report. Follow-ups owned by
the coordinator: (a) enforce or delete `WALL_BUDGET_S`, (b) add the two
register rows before the ko train kernel push.
