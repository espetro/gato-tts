# Per-language train-kernel verification (es/fr/de/ko)

Date: 2026-12-22. Verifier: codex (cross-harness check per docs/autonomy-policy.md;
author was kimi). Verified HEAD: `2029ed3` (kimi landed `842999c` generalization,
then `c2e6c1f` fr/de presets, `8691935` + `2029ed3` build regens while this review
ran; all checks below were re-run against the final HEAD). Early review passes hit
stale/failing builds, which kimi's own regeneration commits then fixed; the final
state is what is reported here.

## Verdict: PASS — everything below green, no fixes required from the verifier

## 1. Aligner model + corpus registry per language — PASS

- `ops/kaggle/es_train/assemble.py:89-124` (LANG_SPECS) and the rendered kernels:
  - es: aligner `jonatasgrosman/wav2vec2-large-xlsr-53-spanish` (build/kernel.py:267),
    corpus `get_spec("mls", "es")` (build/kernel.py:196)
  - fr: aligner `jonatasgrosman/wav2vec2-large-xlsr-53-french` (build/kernel.py:267),
    corpus `get_spec("mls", "fr")` (build/kernel.py:196)
  - de: aligner `jonatasgrosman/wav2vec2-large-xlsr-53-german` (build/kernel.py:267),
    corpus `get_spec("mls", "de")` (build/kernel.py:196)
  - ko: aligner `kresnik/wav2vec2-large-xlsr-korean` (build/kernel.py:268),
    corpus `get_spec("zeroth_korean", "ko")` (build/kernel.py:197)
- Registry ground truth (training/shardprep.py): `mls` is registered for
  es/fr/de (MLS_LANGUAGES loop; indexer "mls", opus tarballs);
  `zeroth_korean`/`ko` registered with indexer "transtxt". All four
  `get_spec(corpus, lang)` calls resolve — exercised by
  `test_per_language_knobs` (ops/kaggle/es_train/tests/test_assemble.py:102-116).
- All four HF aligner model ids exist (API `GET /api/models/<id>` → 200 for
  each on 2026-12-22).

## 2. es-train execution fixes present in the generalized template — PASS

Rendered into every kernel from `ops/kaggle/es_train/kernel_template.py`:

- Opus→flac transcode step: template lines 218-246, in builds at kernel.py:229-246.
  Completeness guard `if converted < 300` retained for opus corpora.
- ko no-op correctness: skip guard selects only rows with suffix `.opus`
  (`if not opus_rows: mark("transcode_skipped"...)`; builds kernel.py:235-237).
  Zeroth-Korean ships flac — verified directly by range-reading the first ~4 MB
  of https://openslr.org/resources/40/zeroth_korean.tar.gz and listing members:
  `test_data_01/003/149/149_003_2332.flac` etc., `.trans.txt` transcripts
  (layout matches the data plan doc and the transtxt indexer). Also the skip
  guard is format-agnostic (any non-opus suffix skips), so it cannot
  mis-transcode even if the format guess were wrong.
- cwd=SHARD_DIR for both subprocesses: align_data at build/kernel.py:271/272
  and training at build/kernel.py:288/289 (`cwd=SHARD_DIR` in both).
- Config-path anchoring at fork root: embedded training/pilot.py
  `resolve_backend` anchors relative `model_config` at the fork
  ("Anchor the config path at the fork instead", training/pilot.py:334-342;
  present in the committed pilot that gets embedded from git HEAD).
- PocketBackend.config_summary: present in committed training/pocket.py:436
  (added in 96d0ea5); embedded copies come from `git show HEAD:training/...`
  (assemble.py:127-141), so all four kernels carry it.

## 3. Compile + assembly tests — PASS

- `python -c "ast.parse(...)"` on all four build/kernel.py: compiles.
- `.venv/bin/pytest ops/kaggle/es_train ops/kaggle/fr_train ops/kaggle/de_train
  ops/kaggle/ko_train -q` → **32 passed** (repeatedly; fr/de/ko dirs have no
  own tests, es_train/tests covers all four languages via LANGS parametrization;
  nothing is a symlink to another suite — one shared test module drives all).

## 4. ko kernel dry-run behavior — PASS (inert-by-design, refuses loudly)

- The ko kernel passes `--train-preset ko-finetune` (build/kernel.py:89), which
  is NOT in the embedded pilot's argparse choices
  `["pilot", "es-finetune", "fr-finetune", "de-finetune"]`
  (training/pilot.py:103-104). Verified locally:
  `python -m training.pilot --train-preset ko-finetune --dry-run` exits with
  `error: argument --train-preset: invalid choice: 'ko-finetune'`.
- Second layer: even if argparse accepted it, `resolve_backend` raises
  `no finetune preset for language 'ko'` for any `-finetune` preset whose
  language is absent from `FINETUNE_LANG_CONFIGS` (es/fr/de only,
  training/pocket.py:171-175, 303-310). No silent wrong training is possible.
- Blocked state is documented in the artifact: ko build/kernel.py:53 writes
  `"model_config_note": "provisional: no released korean.yaml; ko train
  preset not built yet"` into `/kaggle/working/ko_train_config.json`.
- Observation (not a failure): a pushed ko kernel would burn a full run
  (zeroth download + align) before dying at the training argparse check. Since
  the ko kernel must not be pushed before the ko-student-path decision, this is
  academic; an early explicit refuse in the kernel template would be cheaper if
  that ever changes.

## 5. Build freshness — PASS (after kimi's own regen commits)

- `test_build_directory_is_fresh[es|fr|de|ko]` (tests/test_assemble.py:231-245)
  compares each committed build/kernel.py byte-for-byte against a fresh
  assembly: green for all four at HEAD 2029ed3.
- Independent re-run: assembled each language to a temp dir and diffed —
  es/fr/de/ko all byte-identical; kernel-metadata.json also identical.
- Note: mid-review, builds were briefly stale (kimi fixed them in 8691935 and
  2029ed3 before this report). The freshness test caught exactly that.

## es behavior-identity

`git diff 49da089 HEAD -- ops/kaggle/es_train/build/kernel.py` shows only
docstring rewording, the embedded-module evolution (fr/de preset support,
config_summary), and the transcode refactor (`opus_rows` filter + skip guard).
For an all-opus es manifest the transcoded set is identical to the old loop's,
so es rendering is behavior-identical to the previously pushed kernel.

## Metadata

All four kernel-metadata.json: `id` `joqsocjoq/tiny-tts-<lang>-train`,
title `tiny-tts <lang> train` (slug-safe, resolves to the id), private, GPU
T4, internet on. Slugs are lowercase-safe.

## Nits (no action taken)

- `LANG_SPECS["ko"].corpus_size_gb = "~7"` (assemble.py:115) lands in the ko
  kernel docstring, but the zeroth tarball is 9.6 GiB per OpenSLR-40. Comment
  only; still fits the 21 GB disk.
- Uncommitted working-tree files (ops/probes/, training/decoder_probe.py,
  shard_kernel/out-*/ leftovers) are kimi's in-flight work, outside this
  task's scope; they do not affect the committed kernels.

## Constraints honored

training/pocket.py and training/pilot.py untouched by the verifier; eval/
untouched; nothing pushed.
