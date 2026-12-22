# Normalization v5 migration note

Date: 2026-12-22. Spec: `docs/research/2026-12-22-spoken-number-normalization-design.md`.

v5 is selectable with `--normalization-version v5`. The default is still v4 and the M0 gate is still pinned to v4. The stored rows were backfilled at v5 on 2026-12-22 (see below). v1 to v4 are unchanged.

## What changes

For es, fr, de and ko, spelled-out numbers are folded into digits on both the reference and the hypothesis. v5 changes format only: a number with a wrong or missing word still scores as an error. English and every other language go through v4, so their values are identical.

The engine is `eval/ttseval/ml_normalize_common_v2.py`, the parsers are in `ml_spoken_numbers_v1.py`, and each language has a `_normalize_v2.py` table module.

- Punctuation now breaks a number, so two numbers on either side of a comma never merge.
- es, fr, de: cardinals up to 10^9, decimals, ordinals 1 to 31, euro cents, `N Uhr M` / `N heures M` / `las N y M` clock forms, and phone digit runs after a cue word (`más`, `extensión`, `plus`, `poste`, `Durchwahl`). German compounds fold only when the whole token splits into number parts.
- ko: a number folds only when a counter anchors it, or as a digit-by-digit phone reading of at least 7 syllables or after `내선`. This keeps words such as `청구`, `회사` and `오전` alone.
- A repeated or out-of-order scale word stays visible, so `dos mil cuatrocientos tres mil ciento dieciocho` does not become `2403118`.
- Grammatical gender is ignored (`doscientos` and `doscientas` both give `200`).

Three rules go beyond the design. Sino-Korean numerals are accepted before `시` from 13 up, because native hours stop at 12. A short stoplist keeps ordinary Korean words that look like number plus counter (`이번`, `사회`, `만일` and others). After a million word, a written remainder of 4 to 6 digits is added to it (`2 millions 403 118` gives `2403118`).

## Effect on stored rows (v4 to v5)

These come from `ttseval rescore --from-db --dry-run --normalization-version v5`, averaged over utterance rows. WER for es, fr, de and CER for ko.

| lang | ASR | rows | v4 mean | v5 mean | rows whose normalized text changes |
|---|---|---|---|---|---|
| es | whisper-small | 98 | 0.3508 | 0.3397 | 18 |
| es | qwen-0.6b | 84 | 0.5158 | 0.3010 | 42 |
| es | qwen-1.7b | 14 | 0.3748 | 0.2954 | 6 |
| fr | whisper-small | 84 | 0.3185 | 0.3077 | 8 |
| fr | qwen-0.6b | 70 | 0.3409 | 0.2463 | 19 |
| fr | qwen-1.7b | 14 | 0.3227 | 0.2746 | 4 |
| de | whisper-small | 84 | 0.2965 | 0.2792 | 11 |
| de | qwen-0.6b | 70 | 0.3400 | 0.2286 | 25 |
| de | qwen-1.7b | 14 | 0.2174 | 0.2050 | 3 |
| ko | whisper-small | 70 | 0.1913 | 0.1914 | 10 |
| ko | qwen-0.6b | 28 | 0.2530 | 0.1908 | 14 |
| ko | qwen-1.7b | 14 | 0.2037 | 0.1589 | 4 |
| en | all three | 400 | unchanged | unchanged | 0 |

A few Korean rows score higher at v5. When a transcript is already garbled, `5억` becomes `500000000` and `2천` becomes `2000`, which makes a wrong string longer. This is why the qwen3-tts-1.7b Korean whisper cell goes from 0.1959 to 0.2121. A row can also rise slightly with no new error because the reference got shorter (one longform row, 0.029 to 0.030).

Other things to know when reading v5 rows:

- Homographs fold on both sides. `이 일` meaning "this task" changes in reference and hypothesis alike, and can still count as an error if only one side has it.
- The Spanish clock rule drops `y`, so whisper's `las 9 y 17 testigos` now matches the reference `las nueve, diecisiete testigos`.
- Not handled: billions, ordinals above 31, `y media`, `moins le quart`, `halb zehn`, `반`, percentages, fractions, and uncued phone runs in es, fr, de.

## What v5 invalidates

- Do not compare a v4 value with a v5 value for es, fr, de or ko.
- English values are comparable across v4 and v5, but the gate selects rows by the pinned version label, so English rows need re-scoring too.
- v4 rows stay valid at v4. The database is append-only.

## Backfill and the default

`ttseval rescore --from-db` re-scores from the stored `reference` and `hypothesis`, so it needs no audio or transcript files. The older `rescore <run_dir>` cannot reach lanes whose transcripts are not in the manifest.

The gate keeps the newest row per (model, lang, metric, utterance_id) and ignores the run, so `--from-db` appends in the original run order. If a later run already has v5 rows, they are appended again so an older run does not replace them. Running it twice adds nothing.

Order of landing:

1. `ttseval rescore --from-db --normalization-version v5`. Done: 1044 utterance rows appended, the earlier 3054 lines unchanged, and the v4 gate still passes. Run it again after new v4 runs land to give them v5 rows.
2. After an independent review of the changed rows, in one commit, set `NORMALIZATION_VERSION = "v5"` in `eval/ttseval/score.py` and `pinned_version` in `eval/ttseval/gates/m0.json`, and update the tests that assert v4 is the default.

Before the backfill I rehearsed it on a copy of the database. The gate with a temporary v5 pin passed (11 pass, 0 fail, 2 advisory warnings), and all 31 model and language cells had two ASR families.

## Verification

- `eval/tests/test_normalize_v5.py` round-trips numbers from the TypeScript verbalizer (fixtures in `eval/tests/fixtures/`), pins cases from the hardtext suites and the mined transcripts, checks the cases that must stay errors, and checks that English v5 equals v4 on every stored row.
- `eval/tests/test_rescore_from_db.py` covers run order, repeat runs and the dry run.
- The version tuple assertions in `test_normalize_v3.py` and `test_normalize_v4.py` now include v5.

One check is still open. The design asks for someone other than the parser author to read the rows that change. I read the diffs myself and found no harmful folding, so an independent review should happen before the default flips.

## Flip record (2026-12-22)

Independent review: docs/research/2026-12-22-v5-independent-review.md — verdict flip-safe for es/fr/de, flip-with-caveats for ko (CER lengthens on garbled transcripts because wrong numeral tokens expand; correct exposure of real errors, not a fold artifact). Default and m0 pin flipped to v5 in the same commit; 1044 backfilled rows already in eval/db/results.jsonl. English rows byte-identical under both versions.
