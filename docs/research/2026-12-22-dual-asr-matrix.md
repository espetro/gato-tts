# Dual-ASR matrix: whisper-small against qwen3-asr-0.6b on the es, fr, de incumbents

Date: 2026-12-22. Follows `2026-12-22-multilingual-dual-asr.md`.

## What was run

The qwen3-asr-0.6b lane was added to the 12 es, fr and de incumbent runs (piper, kitten-nano, kitten-pico, pocket) with `ttseval transcribe` and `ttseval ingest-asr ... --normalization-version v4`. No audio was synthesized again. A direct read of `eval/db/results.jsonl` shows 14 qwen utterance rows and one language aggregate per run (168 utterance rows), with hypotheses identical to each run's `transcripts-qwen3-asr-0.6b.jsonl`. Every number below is WER under v4 (es, fr, de normalizer v1) on the same wavs for both lanes.

## Per run

"Digits" are utterances whose reference contains a digit (8 per run in es and fr, 7 in de). "No digits" are the rest (6 in es and fr, 7 in de). W is faster-whisper-small, Q is qwen3-asr-0.6b.

| lang | synth | run | W all | Q all | W digits | Q digits | W no digits | Q no digits |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| es | kitten-nano | 4f1ded86 | 0.107 | 0.437 | 0.095 | 0.675 | 0.123 | 0.119 |
| es | kitten-pico | 1c4abb79 | 0.165 | 0.477 | 0.185 | 0.736 | 0.138 | 0.133 |
| es | pocket | c6f5fe58 | 0.457 | 0.444 | 0.658 | 0.617 | 0.189 | 0.213 |
| es | piper | 29beecd1 | 0.741 | 0.909 | 0.792 | 1.118 | 0.672 | 0.630 |
| fr | kitten-nano | b6095fbe | 0.169 | 0.106 | 0.182 | 0.088 | 0.151 | 0.130 |
| fr | kitten-pico | 2f3e83e2 | 0.154 | 0.289 | 0.140 | 0.395 | 0.172 | 0.147 |
| fr | piper | d300ad1e | 0.261 | 0.449 | 0.249 | 0.612 | 0.279 | 0.231 |
| fr | pocket | 98bb5a96 | 0.563 | 0.472 | 0.803 | 0.682 | 0.243 | 0.191 |
| de | kitten-nano | 5a38d8df | 0.176 | 0.277 | 0.214 | 0.393 | 0.139 | 0.162 |
| de | kitten-pico | e9f88bd5 | 0.247 | 0.371 | 0.288 | 0.499 | 0.205 | 0.244 |
| de | piper | 81d0c7f5 | 0.313 | 0.327 | 0.397 | 0.481 | 0.229 | 0.172 |
| de | pocket | cc06a255 | 0.370 | 0.342 | 0.601 | 0.568 | 0.139 | 0.116 |

For reference, the ko lane from the earlier note (melotts `3dcda89c`, CER, n=14): W 0.219 and Q 0.272 overall, 0.177 and 0.278 on digits, 0.293 and 0.261 without.

## Systematic divergence: numbers

The ko pattern repeats in es, fr and de. qwen tends to spell numbers as words, the v1 normalizers do not map those words back to digits, and a correct reading scores as errors.

| lang | digit-reference rows | whisper hypothesis has digits | qwen hypothesis has digits | W mean | Q mean |
| --- | --- | --- | --- | --- | --- |
| es | 32 | 19 | 2 | 0.433 | 0.787 |
| fr | 32 | 24 | 12 | 0.343 | 0.444 |
| de | 28 | 21 | 4 | 0.375 | 0.485 |

It is strongest in es. Averaged over the four synths, qwen minus whisper is +0.87 on es-phones-001, +0.85 on es-numbers-002, +0.68 on es-numbers-001 and +0.36 on es-dates-001. In de the largest is de-numbers-002 (+0.48). qwen's format is not consistent: it wrote `2 403 118` for fr kitten-nano and spelled the same sentence out for fr piper (W 0.08, Q 1.33). That is why fr kitten-nano is the one run where qwen is clearly lower on digits. The reverse also happens: whisper's digit formatting can hide a misreading, as in the pocket adjudication (`2026-12-22-pocket-numbers-adjudication.md`).

## Where the lanes agree

Without digits the two lanes are close: the language means are 0.281 W and 0.274 Q in es, 0.211 and 0.175 in fr, 0.178 and 0.173 in de. In es and fr both lanes put the four synths in the same order on these rows (kitten-nano, kitten-pico, pocket, piper). In de they do not: whisper has pocket and kitten-nano tied at 0.139 with kitten-pico ahead of piper, while qwen has pocket ahead of kitten-nano and piper ahead of kitten-pico.

On all 14 utterances the order changes with the ASR in all three languages. In es, pocket moves ahead of kitten-pico under qwen. In fr, kitten-nano and kitten-pico swap. In de, kitten-pico drops from second to last. Rankings from the overall mean therefore depend on the recognizer's number formatting.

## Failures both lanes hear

These score 0.8 or higher on both lanes, so they are unlikely to be a quirk of one recognizer.

- piper es is poor throughout, including text without digits (0.67 W, 0.63 Q). Six of its utterances are at or above 0.9 on both lanes (abbrev, currency, emails, ordinals, punctuation, urls). The cause was not investigated; its `run.json` records no checkpoint, so check the voice before treating piper es as a baseline.
- pocket collapses into syllable noise on some inputs: es-numbers-002, es-phones-001, fr-numbers-002, fr-phones-001 and de-phones-001. Both transcripts are word salad. es-emails-001 also scores 0.82 on both but is mostly intelligible.

URLs and emails score high for most synths on both lanes. The references are in written form, so part of that is scoring and not audio.

## Skipped runs

| run | reason |
| --- | --- |
| melotts `3544e65f`, `1127a656` | ko, incomplete: 7 utterances and no `summary.json` |
| melotts `20880922` | ko, excluded by scope (melo ko counted as done). It has no qwen rows; only `3dcda89c` does |
| qwen3-tts-0.6b `486fb3bc` | not an incumbent and not in the requested set. The db already holds whisper and qwen rows for it, added outside this backfill |
| all en-only runs and `m1-*` | English, out of scope |

## Limits

- Nobody listened to any clip for this note. "Correct reading scored as error" rests on reading transcripts.
- One run per synth and language, 14 utterances each, 6 to 8 per subset. Differences of a few hundredths are noise-level and no confidence intervals were computed.
- The two lanes are different model families but both can share blind spots, so agreement is not proof that the audio is right or wrong.
- Only 0.6b was run here, not qwen3-asr-1.7b.
- Normalization was not changed. Until the es, fr, de and ko normalizers handle spoken numbers (a new version with a migration note), worse-of-two should not gate these languages. For a trained-model comparison, report both lanes and compare like with like, with the no-digit subset alongside the overall mean.
- `eval/db` and `eval/runs` are gitignored, so the rows and transcripts exist only on this machine.
