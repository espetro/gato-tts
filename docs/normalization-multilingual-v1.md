# Multilingual normalization v1 (es, fr, de)

Migration note for AGENTS.md rule 4. Code: `eval/ttseval/{es,fr,de}_normalize_v1.py`, shared engine `eval/ttseval/ml_normalize_common.py`, dispatch in `eval/ttseval/score.py`, pins in `eval/tests/test_normalize_multilingual.py`.

## Versioning

The harness epoch stays `v4`, so the M0 gate pin and all English rows are untouched. Under the v4 epoch, `normalize(text, lang, "v4")` now routes en to `en_normalize_v4` (unchanged), es/fr/de to their own `*_normalize_v1` modules, and every other language to the generic v1 fold. Each language module is versioned on its own from here: a change to Spanish rules becomes `es_normalize_v2` and a new harness epoch.

No non-English row labeled v4 existed before this change (an earlier accidental set was purged), so v4 rows for es/fr/de never mean two different things. The old es/fr/de rows are labeled v1 and stay in the db for comparison. Rescoring appended v4 rows next to them.

The English v4 normalizer was not touched and the shared engine does not import it. The existing English tests pass unchanged (208 tests in total).

## What each language normalizes

All three: NFC, lowercase, typographic apostrophes and non-breaking spaces folded, punctuation and quote marks dropped (`« »`, `„ “`, `¿ ¡`, ellipsis), numbers canonicalised so `1.247`, `1247`, `1,247` style variants meet where the locale reading is unambiguous, a currency symbol read as its word (`€5` becomes `5 euros`, `$` and `¥` likewise), `+` read as a word with the phone digits joined into one token, digit groups joined by hyphens (3 or more groups) joined into one token, clock times split into hour and minute.

Spanish: dot thousands and decimal comma (`1.247`, `2.403.118`, `1.099,99`, `38,5`), English-style `2,403,118` accepted as well, `9:45` and `9.45` meet, ordinals `1.er`, `2.º`, `3.er`, `2.ª` and the words primero/primer/tercero, `p. m.` / `a. m.`, Dr., Dra., Sr., Sra., Av., Avda., etc., plural folding of euro/dólar/yen/libra.

French: space, narrow no-break space and no-break space thousands (`1 247`, `2 403 118`), decimal comma, English-style `2,403,118` accepted, `9 h 45`, `9h45`, `9:45` and `9 heures 45` meet, ordinals `1er`, `2e`, `2ème`, premier/deuxième/troisième, Dr, Pr, Mme, Mlle, av., bd, etc., plural folding of euro/dollar/yen/livre, elision apostrophes split (`l'av.` and `l'avenue` meet).

German: dot thousands and decimal comma, English-style accepted, `9:45 Uhr` and `9.45 Uhr` meet, ordinal `3.` only when a month or an ordinal noun follows, ordinal words erst-/zweit-/dritt- up to zehnt- in all endings, `ß` folded to `ss`, Dr., Prof., ca., bzw., Nr., z. B., d. h., u. a., usw., `Hauptstr.` becomes `hauptstrasse`, euros/dollars/yens folded to the German singular form.

## What it deliberately does not do

- Spoken number words. A hypothesis that says "mil doscientos cuarenta y siete" still disagrees with a reference that writes `1.247`. Whisper emits digits or words depending on the clip, so this is a large residual on numbers, ordinals and phones. A spoken-number grammar per language is the next step if these categories matter.
- Grammar: gender, number and case agreement, contractions (`del`, `au`, `zum`), compound splitting.
- Names, URLs and emails. They are tokenised as plain words and abbreviation expansion also applies inside an email local part (`dra.x@y` becomes `doctora x y`). The effect is symmetric between reference and hypothesis.
- Ambiguous separators. `1.247` is read as one thousand in es/de, never as a decimal. A French `1,247` is a decimal. An English-style comma grouping needs two or more groups to be read as thousands.
- German time written `9 Uhr 45`, ordinal dates without a month or noun after the `3.`, French `1re` forms other than the listed ones, ordinal words above ten (German) or three (es/fr).
- Singular/plural distinctions for currency are folded on purpose, so `1 euro` and `1 euros` count as equal.

## Effect on the piper runs (whisper-small, 14 utterances per language)

Mean WER, same audio and same transcripts, only the normalization differs. v1 is the previous generic fold, v4 is the new per-language path.

| lang | v1 | v4 (per language) | n |
| --- | --- | --- | --- |
| es | 0.7032 | 0.7409 | 14 |
| fr | 0.3189 | 0.2614 | 14 |
| de | 0.3103 | 0.3128 | 14 |

Spanish went up and German is flat. This is expected and not a regression of the normalizer. A reference such as `1.247` used to be split into two tokens by the v1 fold (`1`, `247`), and now it is one token. The denominator shrinks while whisper-small's real mistakes stay (`12.247`, `2.4 3118`, `uno punt prer`), so the same errors weigh more. Format variants that now meet: the Spanish phone utterance went from 0.375 to 0.077, French `2,403,118`, `9h45` and `Dr`/`Pr` variants are resolved. The Spanish numbers, currency, ordinal and abbreviation utterances are dominated by spoken-word output and misheard digits, which this version does not touch.

## Validity doubt that normalization cannot remove

Two confounds remain and are not fixed by this change. Whisper-small is a weak multilingual recognizer, so a large part of the remaining WER (names, URLs, emails, `uno punt prer` for `1.er`) is the ASR's error rather than the voice's. Piper's es/fr/de voices are also low-quality. Only 14 utterances per language, and none has a second ASR family transcript, so the numbers rank nothing yet. What this change gives is that the remaining gap is no longer inflated by format variants; it does not make a single-ASR es/fr/de WER trustworthy on its own.

## What comparisons this enables

Within one language and one ASR, runs from different TTS models can now be compared on the format categories (numbers, currency, dates, phones, ordinals, abbreviations) without penalising `38,5`, `38,5 €` and `38.5` differently, and without the old `1.247` split. Across languages it does not enable comparison of absolute WER: the three languages have different normalizer scope and different ASR error rates. Comparing against the v1 rows of the same run is valid only as the before/after table above.

Reproduce: `.venv/bin/ttseval rescore eval/runs/<run> --normalization-version v4`, which reads the stored transcripts and appends rows. `eval/db` stays gitignored.

## Korean v1 (added same evening, coordinator)

`ko_normalize_v1.py` joins the v4 epoch: comma thousands canonicalised (Korean uses comma grouping even for 4-digit numbers — `1,247` is one thousand, not a decimal, which needed a `comma_always_thousands` flag added to the shared engine), dot decimals preserved, hyphenated phone digits joined, `₩` mapped to 원. Dates/times need no machinery (년/월/일/시/분 are hangul-marked identically on both sides). Spoken number words are out of scope exactly as in the other languages: when the ASR writes hangul number words where the reference has digits, that remains an honest error for now. Korean is CER-scored (CER_PRIMARY_LANGS), so token spacing does not affect the metric, only character content does. Exact-string pins in eval/tests/test_normalize_ko_v1.py. Engine change is additive and gated: es/fr/de behavior unchanged (216 tests pass).
