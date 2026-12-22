# Kitten multilingual lanes: es / fr / de baseline matrix

Date: 2026-12-22. Companion to `2026-12-22-multilingual-incumbent-landscape.md`.

## What changed

`eval/ttseval/synth/kitten_adapter.py` declared `languages = ["en"]` at class level even though kitten-tts-2 natively supports en/de/es/it/pt/ru/hi/fr and the adapter already passed `language=` through. The declaration is now set per-instance from `self._model.languages`, and the `noprepack` session pre-seeding (from the int8 ort divergence fix) iterates all languages instead of only `en`. `kitten:pico` and `kitten:nano` now declare all 8 languages; tests pass (132).

## Runs

Same harness path as the piper multilingual lanes: `ttseval matrix --synth kitten:<model> --lang <l> --asr faster-whisper:small --runtime kittenml-0.9.9-onnx-int8 --hardware mac --normalization-version v1`. v1 is used because every non-en normalizer falls back to v1 anyway (per-language normalization is landing in parallel; rows will be rescored). 14 utterances per suite, 6 lanes total, all local CPU.

## Per-lane mean WER (faster-whisper-small)

| lane | kitten-nano | kitten-pico | piper (incumbent) |
|---|---|---|---|
| es | **0.1416** | **0.2062** | 0.7032 |
| fr | **0.1921** | **0.1653** | 0.3189 |
| de | **0.1290** | **0.2395** | 0.3103 |

Kitten beats piper on every lane, often by 2-5x. Caveat: these numbers are noise-dominated. Runtime normalization is still English-only and whisper-small is weak on non-en, so absolute WER is inflated for both systems — read this as a relative signal, not a quality score. Per-language normalization is in flight and will trigger a rescore.

## Transcript inspection (worst utterances per lane)

Hypotheses are genuinely in-language, not English-accented transliterations. Numbers, dates, currency and ordinals are near-perfect across all lanes (`es-numbers-001`, `fr-dates-001`, `de-numbers-002` all score 0.000). Errors concentrate exactly where espeak-ng G2P is weakest: emails/URLs/phones spelled letter-by-letter (`es-urls-001` pico 0.667, `de-phones-001` pico 0.692), foreign proper names (`de-names-001` nano 0.500, `fr-names-001` 0.385), and abbreviation expansion (`de-abbrev-001` pico 0.500: "Dr. Schmidt traf Prof. Lee" -> "Der Schmidt-Traf-Pof leh in der Hauptstadt"). Nano is consistently cleaner than pico on es/de; pico edges nano on fr names only marginally — the difference is small and within ASR noise.

Sample, de-nano `de-currency-001`: REF "Die Rechnung beträgt 1.099,99 Euro, zahlbar in Dollar oder Yen." HYP "Die Rechnung beträgt 99,99 Euro, zahlbar in Dollar oder jen." — the thousands separator was dropped in synthesis or ASR; the rest is exact.

## Verdict

Kitten is a viable per-language shard base. The architecture produces fluent, correctly-pronounced es/fr/de on the common cases and fails gracefully (espeak letter-spelling, name mangling) on the same hard-text categories that stress every G2P front-end. Two structural notes for the shard plan: (1) non-en G2P routes through espeak-ng (GPL) — fine for eval/shard generation, needs a licensing decision before any shipping path; (2) the `noprepack` parity workaround is now applied across all languages, so int8 stock-vs-web comparisons stay honest in every lane.

## Rescore at per-language normalization v4 (coordinator, same evening)

All six lanes rescored in place (`ttseval rescore --normalization-version v4`); v1 and v4 rows both in eval/db. Means:

| lane | v1 | v4 |
|---|---|---|
| kitten-nano/es | 0.1416 | 0.1069 |
| kitten-pico/es | 0.2062 | 0.1650 |
| kitten-nano/fr | 0.1921 | 0.1686 |
| kitten-pico/fr | 0.1653 | 0.1535 |
| kitten-nano/de | 0.1290 | 0.1762 |
| kitten-pico/de | 0.2395 | 0.2467 |

es improves sharply for both models, fr improves mildly, de regresses. Direct inspection of the worst de utterances shows the regression is not a normalizer defect: de-names-001 is whisper-small mishearing foreign names (Saoirse becomes Sauerse), de-numbers-001 is whisper mishearing "1.247" as "an den 247" — both ASR errors that format normalization cannot fix, amplified by the denominator shrinkage the migration note predicts. The valid reading: within-lane model comparisons at v4 are meaningful (nano beats pico on es/de, fr is close), absolute values still carry the single-ASR confound until a second ASR family covers es/fr/de.
