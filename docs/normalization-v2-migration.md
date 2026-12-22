# Normalization v2 migration note

2026-12-22. AGENTS.md rule 4 requires a migration note for any change to `eval/ttseval/score.py` normalization, because the change invalidates cross-time comparisons. This is that note.

## What changed

Normalization is now a versioned, named artifact. `score.NORMALIZATION_VERSION` is `v2`; every scored row records the version in `extra.normalization_version`. `ttseval matrix` and `ttseval score-wer` accept `--normalization-version` and default to the latest (`v2`). `ttseval rescore <run_dir> --normalization-version vX` re-scores a run's stored hypotheses from `manifest.jsonl` and appends new rows under the same `run_id`; it never rewrites old rows.

- **v1 (frozen):** NFC, lowercase, replace `[ ^\w\s']` with space, collapse whitespace. This produced the first piper baseline rows.
- **v2:** v1 plus English-only spoken-form alignment in `eval/ttseval/en_normalize.py`. Adapted from OpenAI Whisper's MIT-licensed normalizers (`whisper/normalizers/english.py`, `basic.py`); the number normalizer is ported nearly verbatim with `more_itertools` replaced by a local helper, no new dependency. Deliberate deviations: no contraction expansion, no spelling map, no bracket stripping, and whisper's cosmetic "1"->"one" rewrite is dropped because it breaks symmetry after the ordinal pass. Pipeline: `a.m.`/`p.m.` -> `am`/`pm`; `$`/`€`/`£` -> trailing unit word; thousands commas removed inside digit groups; edge punctuation stripped per token; spelled-out cardinals/ordinals/currency -> digits ("first"->"1st", "two million four hundred three thousand one hundred eighteen"->"2403118", "two dollars and seven cents"->"$2.07"); then v1 punctuation strip, ordinal suffixes dropped (`1st`->`1`), standalone `slash` tokens removed (ASR renders `/` as the word "slash"). Non-English languages get the v1 pipeline under v2; the spoken-form passes are English-only for now.

## What it invalidates

WER/CER values are only comparable within a normalization version. All v1 rows remain in `eval/db/results.jsonl` untouched; v2 rows for the same run carry `rescored_from_version: "v1"`. The v1 aggregate rows predate the `normalization_version` field on aggregates (only utterance rows had it), so filter v1 aggregates by run_id + absence of the field, or just use the utterance rows. `summary.json` files in `eval/runs/` are frozen evidence of the version they ran under and are not regenerated.

## v1 vs v2 on the piper en baseline

Run `20261222T095947Z-piper-7ea1e7fd` (piper 1.9.2 en_US-lessac-low, faster-whisper-small, n=20). Rescored via `ttseval rescore`, 20 new utterance rows + 14 aggregate rows appended; nothing mutated.

Mean WER: **v1 0.1638 -> v2 0.1031** (max stays 0.7000).

| Category | v1 mean | v2 mean | Delta |
|---|---|---|---|
| currency | 0.2500 | 0.0000 | -0.2500 |
| dates | 0.2435 | 0.0000 | -0.2435 |
| ordinals | 0.2857 | 0.0000 | -0.2857 |
| urls | 0.3333 | 0.1667 | -0.1667 |
| longform | 0.0583 | 0.0295 | -0.0288 |
| abbreviations | 0.2527 | 0.2692 | +0.0165 |
| codemix | 0.1429 | 0.1429 | 0 |
| emails | 0.1818 | 0.1818 | 0 |
| homographs | 0.0000 | 0.0000 | 0 |
| names | 0.3500 | 0.3500 | 0 |
| numbers | 0.0000 | 0.0000 | 0 |
| phones | 0.2727 | 0.2727 | 0 |
| punctuation | 0.0000 | 0.0000 | 0 |

The abbreviations uptick is jiwer alignment noise on one already-garbled utterance (hyp "Metproth, Neoncent, Louis Alvay"): merging "p.m."->"pm" shortened the reference by one token and the edit alignment shifted. It is not a normalization regression; the transcription is simply bad.

## Honest read: how much of 0.1638 was artifact

About 37% of the v1 mean was scoring artifact (0.0607 absolute). Every fixed category was a case where the ASR produced a correct spoken rendering that v1 could not align: ordinals ("first" vs "1st"), dates ("March 3" vs "March 3rd", "9.45 a.m." vs "9:45 AM", "12 slash 25" vs "12/25"), currency ("$1099.99" vs "$1,099.99"), spelled-out cardinals in longform, and URL "slash" tokens. The residual 0.1031 is real: names (0.35, proper nouns garbled), phones (0.27, digit substitution "415"->"400"), urls (0.17 residual, "example"->"examble", "files"->"file"), abbreviations (0.27, garbled words), emails and codemix. Normalization cannot legitimately close those; they are piper/ASR weaknesses the baseline matrix exists to expose.

Caveat on the residual itself: it is measured through faster-whisper-small, so part of it is ASR error, not synthesis error. The second ASR lane (Qwen3-ASR, remote) is needed before treating 0.1031 as piper's true floor.
