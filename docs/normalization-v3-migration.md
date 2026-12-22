# Normalization v3 migration note

Date: 2026-12-22. Replaces the earlier v3 draft and the first v3 implementation, which were withdrawn (see "History").
Spec: the independent audit of the harness (claim 1) and docs/normalization-v2-migration.md.
v1 and v2 are frozen and unchanged.
`eval/tests/test_normalize_v2.py` passes unmodified, and `eval/ttseval/en_normalize.py` is byte-identical to its committed v2 state.

## History

The first v3 attempt edited the frozen v2 class while building v3, which broke rule 4.
It also leaked internal class markers (`CARD`) into output and turned the spoken phone digits into nonsense numbers, while its own tests passed.
Those tests had been calibrated against the edited v2.
All 170 rows it wrote were purged from `eval/db` before this implementation.
v3 was never released, so nothing was published under it.

## What v3 is

v3 is a standalone implementation in `eval/ttseval/en_normalize_v3.py`.
It does not reuse the Whisper-derived number normalizer in v2.
Text becomes typed tokens (word, cardinal, ordinal, digit string) held in Python objects, and the output is rendered from them.
No marker text exists, so none can leak.
Reference and hypothesis use the same function.
Non-English text still uses v1.

Principle: unify notation variants of the same thing, never merge what a listener hears differently.

| Topic | v3 behavior | Example |
|---|---|---|
| Ordinals | Own class, rendered with suffix | `third`, `3rd` -> `3rd`; `three`, `3` -> `3`; "March three" is an error against "March 3rd" |
| Currency | Unit is part of the output | `$2.07`, `two dollars and seven cents` -> `2.07 dollars`; `€5` -> `5 euros`; `five` -> `5`; `$0.07`, `seven cents` -> `7 cents` |
| Magnitudes | Scaled, unit kept | `$5 million`, `five million dollars` -> `5000000 dollars`; `5 million` -> `5000000` |
| Number forms | Strict spoken grammar, no cross-form merging | `1,247`, `one thousand two hundred forty seven` -> `1247`; `twelve forty seven` -> `12 47` |
| Years | Only a first part of 19 or 20 joins | `nineteen ninety nine`, `1999` -> `1999`; `twenty twenty six`, `two thousand twenty six` -> `2026` |
| Hyphens | Split like spaces | `twenty-five` -> `25` |
| Separators | Kept as words | `/` -> `slash`, `@` -> `at`, `a.b` -> `a dot b`, `://` -> `slash slash`, `%` -> `percent`, `+1` -> `plus 1` |
| Times | `H:MM`, `H.MM am` split into two numbers | `9:45 AM`, `9.45 a.m.` -> `9 45 am` |
| Decimals | Trailing zeros dropped, spoken `point` supported | `1,023.40` -> `1023.4`; `three point one four` -> `3.14` |

One side effect to know about: the word `colon` directly before `slash` is dropped, because both the written `https://` and the spoken "https colon slash slash" are normal.
Everything else a listener can distinguish stays distinct.

## Digit-run policy for phone numbers and identifiers

The problem: a reference such as `+1 (415) 555-0132` has grouped digits, and the ASR hypothesis for a correct reading may be single spoken digits, the same groups, or one long string.
Side-independent normalization cannot align "singly spoken" with "grouped" digit tokens token by token.

Policy, applied identically to both sides: merge into one digit string.

1. US phone patterns (`(415) 555-0132`, `415-555-0132`, `1 415 555 0132`, with an optional country code 1) become one digit string.
2. A run of 4 or more adjacent single digits (spoken `four four oh seven`, written `4 4 0 7`) becomes one digit string. `oh` counts as a zero only when it touches a single digit.
3. Adjacent written digit groups totalling 10 or more digits become one string, which covers ASR groupings like `1 4 1 15 555 0132`.
4. Shorter runs stay separate tokens, so `one two three` stays `1 2 3`.

The reference above normalizes to `plus 14155550132`, and "plus one four one five five five five zero one three two" gives the same string.

I picked merge-runs over split-everything-into-digits for these reasons:

- Splitting every multi-digit token would also split `1,247` into `1 2 4 7`, which is then identical to the digit-by-digit reading `one two four seven`. That is exactly the cross-form merging the audit objected to, and it affects every number in the suite.
- Merging touches only phone-like and identifier-like runs. Ordinary quantities keep their own token, and `twelve forty seven` still differs from `1,247`.
- Splitting also weights a phone number as 11 tokens, so a single phone row would dominate a short utterance's WER.

The costs, stated plainly:

- An error anywhere in a merged string costs one token, however many digits are wrong. A phone number with one wrong digit and one with five wrong digits score the same. The score says "this number is wrong", not "how wrong".
- Digit-by-digit and grouped readings of the same 4+ digit string are treated as equal (`four four oh seven` and `four thousand four hundred seven` both give `4407`). A listener hears these differently, and v3 does not score the difference.
- A misread extension is still an error (`4000 407` is two tokens against `4407`), but a hypothesis whose ASR garbles the grouping can show one error where the TTS was fine. Rule 3 reduces this but does not remove it.
- Whisper-style ASR writes numbers as digits and drops ordinal suffixes, so any normalizer sees only what the ASR wrote. A TTS that says "third" can be transcribed `3` and will then score as an ordinal error. That is a real limit of one-ASR scoring, not something normalization can fix.

## Results

Corpus: hardtext-en, WER with faster-whisper-small, n=20 per model.
All five runs were rescored through `ttseval rescore --normalization-version v3`.
Each now has 20 utterance rows and 14 aggregate rows tagged `normalization_version: v3` in `eval/db` (170 rows in total).
The v1 and v2 rows were not touched.

| model | v2 mean | v3 mean | delta |
|---|---|---|---|
| phonon-31m | 0.0798 | 0.0720 | -0.0078 |
| pocket | 0.0754 | 0.0947 | +0.0193 |
| piper | 0.1031 | 0.1005 | -0.0026 |
| kitten-nano | 0.1266 | 0.1307 | +0.0041 |
| kitten-pico | 0.1306 | 0.1504 | +0.0198 |

Ranking changes: at v2 the order was pocket, phonon, piper, kitten-nano, kitten-pico.
At v3 it is phonon, pocket, piper, kitten-nano, kitten-pico.
Phonon and pocket swap places.
Pocket's drop comes mostly from urls (a dropped or mangled separator now costs) and dates.
The gap between them (0.0720 vs 0.0947) is small against n=20, so treat the order of the top two as weak evidence.

Per category, v2 -> v3 mean (phonon, pocket, piper, kitten-nano, kitten-pico):

| category | phonon-31m | pocket | piper | kitten-nano | kitten-pico |
|---|---|---|---|---|---|
| abbreviations | 0.077 -> 0.115 | 0.077 -> 0.077 | 0.269 -> 0.269 | 0.077 -> 0.077 | 0.077 -> 0.077 |
| codemix | 0.000 -> 0.000 | 0.000 -> 0.000 | 0.143 -> 0.143 | 0.000 -> 0.000 | 0.071 -> 0.071 |
| currency | 0.000 -> 0.000 | 0.143 -> 0.154 | 0.000 -> 0.000 | 0.000 -> 0.000 | 0.000 -> 0.000 |
| dates | 0.071 -> 0.125 | 0.000 -> 0.062 | 0.000 -> 0.077 | 0.036 -> 0.170 | 0.036 -> 0.170 |
| emails | 0.364 -> 0.214 | 0.364 -> 0.429 | 0.182 -> 0.214 | 0.727 -> 0.786 | 0.727 -> 0.786 |
| homographs | 0.000 -> 0.000 | 0.000 -> 0.000 | 0.000 -> 0.000 | 0.000 -> 0.000 | 0.000 -> 0.000 |
| longform | 0.011 -> 0.000 | 0.011 -> 0.000 | 0.029 -> 0.019 | 0.011 -> 0.000 | 0.011 -> 0.000 |
| names | 0.150 -> 0.150 | 0.156 -> 0.156 | 0.350 -> 0.350 | 0.256 -> 0.256 | 0.306 -> 0.306 |
| numbers | 0.083 -> 0.111 | 0.083 -> 0.111 | 0.000 -> 0.000 | 0.033 -> 0.033 | 0.033 -> 0.033 |
| ordinals | 0.000 -> 0.000 | 0.000 -> 0.000 | 0.000 -> 0.000 | 0.000 -> 0.000 | 0.000 -> 0.000 |
| phones | 0.364 -> 0.111 | 0.182 -> 0.111 | 0.273 -> 0.111 | 0.364 -> 0.000 | 0.273 -> 0.222 |
| punctuation | 0.000 -> 0.000 | 0.000 -> 0.000 | 0.000 -> 0.000 | 0.000 -> 0.000 | 0.000 -> 0.000 |
| urls | 0.000 -> 0.000 | 0.083 -> 0.278 | 0.167 -> 0.111 | 0.583 -> 0.722 | 0.583 -> 0.722 |

Reading the movements:

- phones fell for everyone (the false-error fixes). Kitten-nano reads it perfectly, and the rest still carry real digit errors (piper 415 to 400 and 555 to 155, kitten-pico `4000 407`, pocket `407`, phonon a garbled ASR grouping).
- dates rose because a dropped ordinal or the `/` separator now counts. For example, kitten-nano and kitten-pico say "december 25" for `12/25`, and piper's ASR text has `March 3` for `March 3rd`.
- urls rose for pocket and the kittens because dropped or mangled separators and the `dot` words now count.
- v2 reported zero on currency and ordinals for most models. Under v3 those are still zero for four models, so there the zero is now real evidence. Pocket's currency row rose (`1099999` has no unit and the wrong shape).
- emails are noisy at n=1 per category. Do not rank on them.

## Erratum for the v2 migration note

The v2 note says currency symbols become a trailing unit word and that `two dollars and seven cents` becomes `$2.07`.
The v2 code did not do that: a later punctuation strip removed the symbol, so the output was `2 07`, and `$5`, `5 euros`, `five pounds` and `five` all became `5`.
So v2 currency scores were a number-reading check only.

Other v2 behavior the note did not state as a limitation:

- `third`, `three`, `3rd` and `3` all collapsed to `3`, so v2 zeros on ordinals and dates are not evidence of correct ordinal speech.
- `slash` was deleted on both sides, so a TTS that skipped separators was not penalized.
- `+1` became `1` and spoken digit runs merged into one token against grouped reference digits, which inflated phone rows. `twenty-five` was not converted.
- `$5 million` and `5 million` normalized differently.

The v2 numbers are arithmetically right for what v2 measured.
Treat v2 currency, ordinal, date, url and phone category values as measurement artifacts, not as synthesis quality.

## Comparability

Rows carry `normalization_version`. Compare only within a version.
New scoring defaults to v3.
The M0 gate pins the current version, so it now reads the v3 rows.

## Verification

- `uv run pytest` in `eval/`: 73 passed, with `test_normalize_v2.py` unmodified. The one edit to an existing test is `test_core.py`, which asserted the default version was `v2` and now asserts `v3`.
- `eval/tests/test_normalize_v3.py` asserts exact normalized strings for every case in the audit plus the regression cases, and checks that no internal marker or non-canonical token appears in the output of 20 diverse inputs and of every stored reference and hypothesis.
- The v3 table above was computed directly from `eval/db`.
