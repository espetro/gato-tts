# Normalization v4 migration note

Date: 2026-12-22. Spec: `docs/research/2026-12-22-asr-divergence-analysis.md` Part 4 and the acceptance constraint from `docs/research/2026-12-22-pocket-numbers-adjudication.md`.
v1, v2 and v3 are frozen and unchanged. `eval/ttseval/en_normalize_v4.py` is a standalone copy of the v3 design with the changes below.
v3 stays selectable with `--normalization-version v3`.

## Principle

v4 canonicalizes FORMAT only. It never repairs a content error.
A spelled-out number and its digit form are one thing. A number with a word missing is not.

## The five defects

| id | v3 output | v4 output | status |
|---|---|---|---|
| G1 spoken digit runs | `one four fifteen five five five zero one three two` -> `1 4 15 5550132` | `14155550132` | fixed, narrower than the simulation |
| G2 spoken decimals | `one thousand twenty-three point forty` -> `1023 point 40` | `1023.4` | fixed |
| G2 spoken decimals | `three point one thousand four hundred fifty nine` -> `3.1 thousand 459` | `3.1459` | fixed |
| G3 repeated scale word | `two thousand four hundred three thousand one hundred eighteen` -> `2403 thousand 118` | `2403 thousand 118` | **rejected on purpose** |
| G4 abbreviations | `dr`, `prof`, `st`, `ave` kept apart from their expansions | folded to `doctor`, `professor`, `saint`, `avenue` | fixed |
| G5 scaled number plus group | `2 million 403,118` -> `2000000403118` | `2403118` | fixed |

### Where the analysis and the simulation conflicted

The analysis listed G3 as "wanted `2403118`". The pocket adjudication later showed that pocket really drops the word "million" when it reads multi-million numbers, and that qwen-0.6b and qwen-1.7b transcribe that audio identically as "two thousand four hundred three thousand one hundred eighteen". Turning that into `2403118` would score a real synthesis defect as perfect. So G3 is not implemented, and the constraint is pinned by tests:

- `two thousand four hundred three thousand one hundred eighteen` stays `2403 thousand 118`, which is WER-distinct from the reference "The population grew from 2,403,118 to 2,511,006 in one decade."
- `two million four hundred three thousand one hundred eighteen` becomes `2403118` and scores 0.0 against that reference.
- `two thousand four hundred three one hundred eighteen`, `2 403118` and `2 403,118` stay unrepaired.

The simulated G1 rule in `scripts/asr_divergence_analysis.py` merged any run of two or more adjacent integer tokens. That would also join a dropped-group-word fragment such as `2 403 118` into `2403118`. v4 uses two guarded tiers instead:

1. Written groups of any size and spoken numbers below 100 join when the run totals 10 or more digits (v3 already did this for written groups).
2. A run made only of digit strings, single digits, spoken numbers below 100 and written groups of at most two digits joins from 7 digits.

Spoken numbers of 100 or more, and any number carrying a scale word, never join a run. The cost: a qwen hypothesis that reads a phone number in hundreds ("four hundred fifteen five fifty five") stays unmerged, so v4 recovers less than the simulation on that shape. Also, G5 needs the scale word to be present, so `2 403118` stays an error.

Other choices:

- `dash` read aloud inside a phone number is not merged. A listener hears it, so it is a content error (piper reads the hyphen of `555-0132` aloud).
- G4 folds only the four pairs from the analysis. `st` is read as saint and `dr` as doctor, so `St.` meaning street and `Dr.` meaning drive still differ from their expansions. `no`/`number` and `mr`/`mister` are not folded, because `no` is an ordinary word.
- G2 accepts single digits, `oh`, two-digit groups and one cardinal of 100 or more after `point`. `point one forty nine` reads as `.149`.

## Effect, per category (mean over the five baseline models, v3 -> v4)

| category | whisper | qwen-0.6b | qwen-1.7b (offline, not a gate row) |
|---|---|---|---|
| abbreviations | 0.1231 -> 0.0846 | 0.2000 -> 0.1000 | 0.1250 -> 0.0192 |
| currency | 0.0308 -> 0.0308 | 0.1538 -> 0.0615 | 0.1538 -> 0.0385 |
| numbers | 0.0578 -> 0.0578 | 0.1378 -> 0.0911 | 0.1139 -> 0.1139 |
| phones | 0.1111 -> 0.1111 | 0.3778 -> 0.2222 | 0.2778 -> 0.0556 |
| every other category | unchanged | unchanged | unchanged |

Unchanged categories: codemix, dates, emails, homographs, longform, names, ordinals, punctuation, urls.
The qwen-1.7b column is recomputed from the lane transcripts by `scripts/v4_effect_tables.py`, which also prints every table in this note. The 1.7b transcripts were never ingested into the db.

### Per model and category, every cell that moves (v3 -> v4)

| backend | model | category | v3 -> v4 |
|---|---|---|---|
| whisper | kitten-nano | abbreviations | 0.0769 -> 0.0000 |
| whisper | kitten-pico | abbreviations | 0.0769 -> 0.0000 |
| whisper | phonon-31m | abbreviations | 0.1154 -> 0.0769 |
| qwen-0.6b | kitten-nano | abbreviations | 0.1923 -> 0.0769 |
| qwen-0.6b | kitten-pico | abbreviations | 0.2308 -> 0.0769 |
| qwen-0.6b | kitten-pico | numbers | 0.1000 -> 0.0333 |
| qwen-0.6b | phonon-31m | abbreviations | 0.1538 -> 0.0000 |
| qwen-0.6b | phonon-31m | currency | 0.2308 -> 0.0000 |
| qwen-0.6b | phonon-31m | numbers | 0.2222 -> 0.1111 |
| qwen-0.6b | phonon-31m | phones | 0.5556 -> 0.1111 |
| qwen-0.6b | piper | abbreviations | 0.3077 -> 0.2692 |
| qwen-0.6b | pocket | abbreviations | 0.1154 -> 0.0769 |
| qwen-0.6b | pocket | currency | 0.3846 -> 0.1538 |
| qwen-0.6b | pocket | numbers | 0.3333 -> 0.2778 |
| qwen-0.6b | pocket | phones | 0.7778 -> 0.4444 |
| qwen-1.7b | kitten-nano | abbreviations | 0.1538 -> 0.0000 |
| qwen-1.7b | kitten-pico | abbreviations | 0.1538 -> 0.0000 |
| qwen-1.7b | phonon-31m | abbreviations | 0.1154 -> 0.0000 |
| qwen-1.7b | phonon-31m | currency | 0.2308 -> 0.0000 |
| qwen-1.7b | phonon-31m | phones | 0.5556 -> 0.1111 |
| qwen-1.7b | pocket | currency | 0.3846 -> 0.1538 |
| qwen-1.7b | pocket | phones | 0.5556 -> 0.1111 |

Pocket's remaining 0.1538 currency and 0.4444 phones are real: pocket speaks `1099 9999` for `$1,099.99`, and drops digits in the phone number.

### Simulation versus reality

The analysis predicted qwen-0.6b phones 0.3778 -> 0.1778 and qwen-1.7b phones 0.2778 -> 0.0556. The 1.7b figure matches exactly. The 0.6b figure lands at 0.2222. The gap is one cell: piper's qwen-0.6b phones row stays at 0.5556 (the simulation had it near 0.33). That row reads "one four hundred fifteen five hundred fifty five dash zero one three two", which v4 leaves as `1 415 555 dash 0132`. Closing it needs joining 3-digit written groups below 10 digits, which is the same rule that would repair `2 403 118`, so I did not do it. The currency category was not in the simulation (it was G2, not G1) and now moves 0.1538 -> 0.0615 for qwen-0.6b.

## Gate-grade matrix, worse of both lanes (v4)

Cell value is the worse of whisper-small and qwen3-asr-0.6b for that model and category. Macro is the mean over categories.

| category | kitten-pico | kitten-nano | phonon-31m | pocket | piper |
|---|---|---|---|---|---|
| abbreviations | 0.077 | 0.077 | 0.077 | 0.077 | 0.269 |
| codemix | 0.071 | 0.143 | 0.000 | 0.000 | 0.143 |
| currency | 0.000 | 0.000 | 0.000 | 0.154 | 0.154 |
| dates | 0.170 | 0.170 | 0.125 | 0.062 | 0.077 |
| emails | 0.786 | 0.786 | 0.214 | 0.429 | 0.214 |
| homographs | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| longform | 0.014 | 0.000 | 0.000 | 0.000 | 0.019 |
| names | 0.306 | 0.256 | 0.406 | 0.206 | 0.350 |
| numbers | 0.033 | 0.033 | 0.111 | 0.278 | 0.000 |
| ordinals | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| phones | 0.222 | 0.000 | 0.111 | 0.444 | 0.556 |
| punctuation | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| urls | 0.722 | 0.722 | 0.222 | 0.278 | 0.111 |
| macro | 0.1778 | 0.1513 | 0.0867 | 0.1220 | 0.1346 |

Macro, worse of both lanes, v3 -> v4: kitten-pico 0.1837 -> 0.1778, kitten-nano 0.1588 -> 0.1513, phonon-31m 0.1590 -> 0.0867, pocket 0.1726 -> 0.1220, piper 0.1376 -> 0.1346.
Ranking by worse-of macro, best first: at v3 piper 0.1376, kitten-nano 0.1588, phonon-31m 0.1590, pocket 0.1726, kitten-pico 0.1837. At v4 phonon-31m 0.0867, pocket 0.1220, piper 0.1346, kitten-nano 0.1513, kitten-pico 0.1778. Phonon and pocket move up because most of their v3 qwen penalty was format.

The M0 gate (`python -m ttseval.gate`, config pinned to v4) passes: 10 checks pass, 0 fail, 3 advisory warnings (category coverage, published-WER sanity, multilingual coverage missing es, fr, de, ko).

## What v4 invalidates

- Every v3 row is still valid at v3 and unchanged in the db. Do not compare a v3 value with a v4 value.
- Any qwen-lane number quoted at v3 (phones, currency, numbers, abbreviations) measured formatting as much as synthesis. The "qwen excess over whisper" in the divergence analysis is superseded for those categories.
- Per-model rankings that mixed whisper v3 and qwen v3 rows (the worse-of ordering above) change; see the ranking line.
- The M0 gate pin moved from v3 to v4 (`eval/ttseval/gates/m0.json`). A gate run against v3 rows now fails the pin check by design.
- Whisper rows move only in abbreviations (kitten-nano, kitten-pico, phonon-31m), because whisper writes digits already.
- Non-English rows use v1 and are identical at every version. The three piper es, fr, de runs were not rescored at v4. Doing so would make them visible to the gate, which then fails the dual-ASR check because those runs have no second ASR family yet; I rescored them once, saw that, and removed those 84 rows again.

## Errata on v3

- v3 scored `2 million 403,118` as the 13-digit string `2000000403118` (G5), and the spoken form `2 million four hundred three thousand one hundred eighteen` as two separate tokens. Both were format errors scored as content errors.
- v3 did not join spoken numbers below 100 into digit runs, so a correctly spoken phone number scored as five tokens (G1).
- v3 could not read `point forty`, or a cardinal after `point` (G2).
- v3 treated `dr`/`doctor`, `prof`/`professor`, `st`/`saint`, `ave`/`avenue` as different words (G4). That inflated abbreviations for both backends.
- The v3 migration note's statement that spoken and written digit groups are "merged on both sides" was true only for written groups of 10 or more digits and single-digit runs of 4 or more.
- v3 correctly scored a dropped "million" as an error (via `2403 thousand 118`), and v4 keeps that.

## Verification

- `eval/tests/test_normalize_v4.py` pins exact strings for every defect case with its v3 and v4 output, both directions of the million constraint, a 28-case table of v3-correct behavior that must not change (checked against v3 and v4), and a marker-leak check.
- `uv run pytest` in `eval/`: 132 passed. Two existing tests changed: `test_core.py` asserts the default version is now v4, and `test_normalize_v3.py` asserts the registry tuple includes v4. v3 behavior assertions are untouched.
- Every table above comes from `scripts/v4_effect_tables.py` reading the db. The v3 side is the stored v3 rows, the v4 side is rows written by `ttseval rescore` and `ttseval ingest-asr` with `--normalization-version v4`.
