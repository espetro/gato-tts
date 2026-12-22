# Train-kernel generalization: one assembler, four languages

Date: 2026-12-22. Status: assembled, not pushed (the coordinator owns all
pushes and the GPU session budget).

## What changed

`ops/kaggle/es_train/assemble.py` was es-specific; it now renders the
first-shard fine-tune kernel for **es/fr/de/ko** from one template:

```sh
python3 ops/kaggle/es_train/assemble.py es   # -> ops/kaggle/es_train/build/
python3 ops/kaggle/es_train/assemble.py fr   # -> ops/kaggle/fr_train/build/
python3 ops/kaggle/es_train/assemble.py de   # -> ops/kaggle/de_train/build/
python3 ops/kaggle/es_train/assemble.py ko   # -> ops/kaggle/ko_train/build/
```

`kernel_template.py` is now a real template: every per-language fact is a
`%%TOKEN%%` substituted at assembly time, and the assembler refuses to
write a kernel with unrendered tokens. `python3 assemble.py <lang>
--dry-run` prints the exact kernel.py, metadata and push command.

The es-rendered kernel is behavior-identical to the kernel currently
running on Kaggle: same corpus (`mls/es`, limit 320, seed 0), same aligner,
same `es-finetune` argv, same shard/artifact layout. The only code change
is the transcode guard below, which is a no-op for an all-opus manifest.

## Per-language knobs (LANG_SPECS in assemble.py)

| Knob | es | fr | de | ko |
|---|---|---|---|---|
| corpus (`get_spec`) | `mls/es` | `mls/fr` | `mls/de` | `zeroth_korean/ko` |
| aligner | jonatasgrosman/…-spanish | …-french | …-german | kresnik/wav2vec2-large-xlsr-korean |
| model_config | `pocket_tts/config/spanish.yaml` | `french.yaml` | `german.yaml` | `spanish.yaml` (provisional) |
| train preset | `es-finetune` | `fr-finetune` | `de-finetune` | `ko-finetune` |
| ear check | hardtext-es 001 rows | hardtext-fr | hardtext-de | hardtext-ko |
| output naming | `es_out`, `es_train_config.json` | `fr_…` | `de_…` | `ko_…` |
| marker | `ES-KERNEL` | `FR-KERNEL` | `DE-KERNEL` | `KO-KERNEL` |

Ear-check sentences are no longer hardcoded: the assembler takes the first
`numbers`, `dates` and `abbreviations` row of `eval/ttseval/suites/hardtext-<lang>.jsonl`
(the es kernel's original pick generalized).

## What stays shared, and why

Everything execution-proven on the es run stays identical for all
languages: fork pin + license check, the weights-mirror rewrite (HF is
tokenless on Kaggle), shard build (`build_shard_streaming`, limit 320,
seed 0, corpus archive deleted), CTC alignment via upstream
`align_data.py` with cwd pinned to SHARD_DIR, the 9 h wall backstop, the
training argv knobs (3000 steps, batch 8, accum 8, ckpt 500/keep 3), and
the artifact publish list. These are venue and recipe facts, not language
facts; drifting them per language would invalidate the es proof's
transfer.

## The flac no-op (ko)

MLS ships opus end to end; sphn cannot decode opus, so opus clips are
transcoded to flac and the manifest rewritten (execution-discovered, pilot
v7 follow-on). Zeroth-Korean ships flac already, so the transcode step now
counts opus rows first and skips (`transcode_skipped` marker) when there
are none. The hard completeness check (`converted < 300`) still guards
opus corpora; for an all-flac corpus conversion is trivially complete.

## Known gaps, explicitly out of scope here

- **Train presets**: only `es-finetune` exists in `training/pocket.py`.
  The preset *name* is a template knob, so fr/de/ko kernels render with
  `<lang>-finetune`, but those presets do not exist in the glue yet.
  Building them is a follow-up once the es proof validates the recipe;
  until then the fr/de/ko kernels assemble cleanly but would fail at the
  `--train-preset` lookup if pushed. The glue side (`training/pocket.py`)
  was out of scope for this task.
- **ko model_config**: the pinned fork ships no `korean.yaml` (design doc
  section 5: no released Korean variant). The ko kernel anchors
  `spanish.yaml` and carries a `model_config_note` in its run record
  saying so; the real ko config decision (warm-start cross-language with
  `reset_text_embedding`, or scratch + trained tokenizer) belongs to the
  ko preset work.
- **ko aligner vocab**: kresnik's Korean char coverage must be verified on
  the ko shard before the ko run (provenance register).

## Embedded sources come from git HEAD

All three kernel assemblers (pilot, shard_kernel, es_train) now embed
`training/` modules from `git show HEAD:training/<name>`, not the working
tree. The committed `build/` dir is the pushed artifact; embedding
uncommitted edits would ship unreviewed code and break the
build-freshness tests whenever `training/` is dirty mid-work. Consequence:
commit a training change first, then re-assemble; the freshness tests
(`ops/kaggle/*/tests`) enforce it.

## Checklist: adding a new language

1. Corpus: register the (corpus, lang) spec in `training/shardprep.py`
   with license verified per `docs/provenance-register.md` (hard rule 2).
2. Aligner: add an Apache-2.0 (or reviewed-license) char-level CTC
   wav2vec2 row to the training-time aligners table in
   `docs/provenance-register.md`.
3. `hardtext-<lang>.jsonl` suite with at least one `numbers`, `dates` and
   `abbreviations` row (suite-integrity rule: append-only).
4. A `LangSpec` entry in `assemble.py` LANG_SPECS: corpus_key,
   corpus_size_gb, aligner_model, model_config_yaml, train_preset,
   config_note if provisional.
5. A released `pocket_tts/config/<lang>.yaml` in the pinned fork (or a
   recorded provisional choice), and a `build_<lang>_finetune_args`
   preset in `training/pocket.py` (glue follow-up).
6. `python3 ops/kaggle/es_train/assemble.py <lang>`, commit
   `ops/kaggle/<lang>_train/build/`, extend
   `ops/kaggle/es_train/tests/test_assemble.py` (EXPECTED_KNOBS +
   LANGS), run `.venv/bin/pytest ops/kaggle -q`.

## Testing

`ops/kaggle/es_train/tests/test_assemble.py` now covers all four
languages: metadata contract, per-language knobs (corpus/aligner/config/
preset/naming), ear-check provenance from the suites, the ko flac no-op,
token-free rendering, and committed-build freshness for every language's
build dir. Collection fixes (pytest `norecursedirs` for the vendored
`out*/` fork checkouts; `__init__.py` in the ops test dirs; by-path module
loads) make `.venv/bin/pytest ops/kaggle -q` and
`.venv/bin/pytest training/tests -q` both pass in one session.
