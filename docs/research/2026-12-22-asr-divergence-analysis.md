# ASR lane divergence analysis: qwen-0.6b vs qwen-1.7b vs faster-whisper-small

Date: 2026-12-22. Question: how much of qwen-0.6b's WER excess over whisper is ASR capacity, how much is a number-format normalization gap in v3, and how much is a real synthesis error that whisper misses. Everything below was computed offline, read-only, from the append-only database and the Kaggle lane artifacts. No row was written to `eval/db/results.jsonl`; per the "nothing grades itself" rule in `AGENTS.md`, gate rows still come only from the harness paths (`ttseval matrix` and `ttseval ingest-asr`). The numbers in this note are research material, not gate measurements.

## Verdict up front

Keep the gate lane as it is structurally: gate on the worse of the two independent ASR families (whisper plus a qwen-family backend), and do not relax it to whisper alone. The evidence for that is in Part 5: on pocket en-numbers-003 the whisper transcript is a perfect match for the reference (WER 0.000) on audio that, under the most likely reading, does not contain the reference reading, and only the qwen lane flags it.

Do not switch the qwen member of the lane from 0.6b to 1.7b to fix the current numbers. The 0.6b excess is not mostly an ASR capacity problem. Across 100 English utterances at normalization v3, qwen-0.6b makes 72 word errors against whisper's 73, and 36 number errors against whisper's 24. The whole divergence lives in the number channel, and most of that channel is a v3 formatting gap plus a small set of specific digit slips, not general recognition weakness.

The one thing that should change before the qwen lane is used to enforce a numeric WER ceiling is normalization itself. v3 has at least five distinct defects that penalize any ASR that spells numbers out (Part 4). A simulated v4 rule that merges adjacent digit runs drops the qwen-0.6b phones category from 0.3778 to 0.1778 and the qwen-1.7b phones category from 0.2778 to 0.0556, at a cost of about 0.01 macro WER overall. Once that lands, the 0.6b versus 1.7b choice becomes a genuine capacity question, and then 1.7b is the better pick because its marginal GPU cost is measured as essentially zero (Part 6).

## Method and reproduction

The analysis script is `scripts/asr_divergence_analysis.py`. It is analysis-only: it reads `eval/db/results.jsonl` (the v3 whisper rows of the five baseline runs), the eight lane transcripts in `ops/kaggle/asr-lane/out-models/`, and the piper lane transcript in `ops/kaggle/asr-lane-out2/transcripts.jsonl`. It writes nothing. It imports `ttseval.score.error_rate` and `ttseval.score.normalize` so that scoring uses the harness normalizer and the harness error-rate function, with `version="v3"` everywhere.

```bash
.venv/bin/python scripts/asr_divergence_analysis.py            # corpus and category tables
.venv/bin/python scripts/asr_divergence_analysis.py --cases    # worst divergences, side by side
.venv/bin/python scripts/asr_divergence_analysis.py --attrib   # attribution of the excess
```

Two caveats about the script. First, the bucketing logic is an analysis heuristic, not a harness concept; it splits each hypothesis into a word channel and a number channel, folds a small set of abbreviation and expansion pairs (`doctor`/`dr`, `professor`/`prof`, `saint`/`st`, `avenue`/`ave`, `mister`/`mr`, `number`/`no`) so that surface expansion does not read as a content error, and then compares each hypothesis against the reference and against the whisper hypothesis. Second, mixed cases exist where a single utterance carries more than one kind of divergence; the case table in Part 3 states the mixture explicitly rather than forcing one label.

Whisper rows are the local faster-whisper-small baseline runs; qwen rows are the Kaggle T4 lane. Same wavs, different machines, so the comparison is fair for transcription content but not for latency.

## Part 1: corpus-level WER at v3

Both readings are given because they answer different questions. Macro is the mean of the 20 per-utterance WERs and is what the gate's `metric_thresholds` check uses. Corpus is the WER of the joined corpus, which weights long utterances more and is the more stable of the two at n=20.

| model | whisper macro / corpus | qwen-0.6b macro / corpus | qwen-1.7b macro / corpus |
|---|---|---|---|
| kitten-pico | 0.1504 / 0.1035 | 0.1407 / 0.1035 | 0.1316 / 0.0985 |
| kitten-nano | 0.1307 / 0.0934 | 0.1327 / 0.0960 | 0.1267 / 0.0909 |
| phonon-31m | 0.0720 / 0.0404 | 0.1567 / 0.0833 | 0.0873 / 0.0455 |
| pocket | 0.0947 / 0.0581 | 0.1647 / 0.0884 | 0.1303 / 0.0682 |
| piper | 0.1005 / 0.0682 | 0.1236 / 0.0758 | not measured |

The 1.7b column reproduces the ad-hoc numbers already recorded in `docs/research/2026-12-22-kaggle-asr-lane.md` (0.1316, 0.1267, 0.0873, 0.1303), which is a useful consistency check on the pipeline. There is no 1.7b artifact for piper: the piper lane ran only 0.6b, so any move to a 1.7b lane is currently a mixed lane and needs a new kernel push.

The 1.7b model closes most of the gap on phonon-31m (0.0873 against whisper's 0.0720) and part of it on pocket (0.1303 against 0.0947). It does not change kitten-pico or kitten-nano, where whisper is already the worse backend.

Gate impact of a straight swap, taking the worse of whisper and the qwen backend per cell: phonon-31m 0.1567 to 0.0873, pocket 0.1647 to 0.1303, kitten-nano 0.1327 to 0.1307, kitten-pico unchanged at 0.1504 (whisper is the worse backend there), piper unchanged at 0.1236 (no 1.7b artifact).

## Part 2: where the excess actually lives

Error counts, not WER, are the right unit here because WER on a 9-token utterance is dominated by one token. Over the 100 English utterances (five models, 20 each), counting aligned errors and calling an error a number error when either side of the error carries a digit:

| backend | word errors | number errors |
|---|---|---|
| whisper | 73 | 24 |
| qwen-0.6b | 72 | 36 |
| qwen-1.7b (80 utterances) | 43 | 25 |

qwen-0.6b is one word error better than whisper and twelve number errors worse. That is the whole story of the divergence: qwen-0.6b is not a weaker recognizer than whisper-small on this corpus, it is a more literal one, and v3 does not canonicalize the surface form it produces.

Per model, same counting:

| model | whisper word / number | qwen-0.6b word / number | qwen-1.7b word / number |
|---|---|---|---|
| kitten-pico | 15 / 7 | 13 / 5 | 14 / 4 |
| kitten-nano | 14 / 4 | 13 / 4 | 11 / 4 |
| phonon-31m | 8 / 6 | 14 / 9 | 9 / 5 |
| piper | 19 / 3 | 19 / 5 | not measured |
| pocket | 17 / 4 | 13 / 13 | 9 / 12 |

The word-level excess is concentrated in phonon-31m (qwen-0.6b is 6 word errors worse there) and that is a proper-noun effect: `en-names-001` and `en-names-002` are where qwen-0.6b mishears names ("Chiwetel Ejiofor" becomes "Chweitel E G O four", "Katarzyna" becomes "Khatanzadeh" or "Kadyrov"). qwen-1.7b fixes most of it (phonon-31m names category 0.4056 to 0.1000). This is the one place where the divergence is honestly a capacity problem, and it is a capacity problem of the 0.6b model, not of the qwen family.

The number-level excess is concentrated in pocket (qwen 13 number errors against whisper's 4) and in the phones and currency categories across models.

## Part 3: case-by-case classification of the worst divergences

The two cases named in the task, plus the rest of the ranked list. `v3` shows the normalized string that the scorer actually compares, so the reader can see which difference is a formatting artifact and which is a content error.

| model / utterance | whisper | qwen-0.6b | qwen-1.7b | classification |
|---|---|---|---|---|
| pocket en-phones-001 | 0.111 | 0.778 | 0.556 | mixed: one real synthesis error, one 0.6b ASR slip, one format gap |
| pocket en-numbers-003 | 0.000 | 0.500 | 0.500 | probable real synthesis error (pocket number expansion), masked by whisper |
| phonon-31m en-phones-001 | 0.111 | 0.556 | 0.556 | mixed: real synthesis error (extension 4407) plus qwen digit slip ("fifteen" for "five") plus format gap |
| piper en-phones-001 | 0.111 | 0.556 | n/a | normalization gap only (qwen content is correct, segmentation is not) |
| phonon-31m en-names-001 | 0.300 | 0.700 | 0.200 | qwen-0.6b capacity (proper nouns); 1.7b fixes most of it |
| phonon-31m en-numbers-002 | 0.333 | 0.667 | 0.333 | qwen-0.6b digit slip ("3.1459" became "3.1") plus spoken-decimal format gap; 1.7b fixes the slip |
| kitten-pico en-abbrev-001 | 0.154 | 0.462 | 0.308 | mixed: format gap (prof/professor, st/saint, ave/avenue) plus 0.6b capacity ("Lee" became "Leon") |
| kitten-nano en-abbrev-001 | 0.154 | 0.385 | 0.308 | format gap plus a small spoken-time artifact ("5:00 p.m.") |
| phonon-31m en-currency-001 | 0.000 | 0.231 | 0.231 | normalization gap only (spoken decimal "twenty-three point forty" is not parsed by v3) |
| pocket en-currency-001 | 0.154 | 0.385 | 0.385 | real synthesis error, both ASRs wrong, they disagree on the wrong form |
| phonon-31m en-urls-001 | 0.000 | 0.222 | 0.000 | normalization gap ("two zero twenty six" for "2026") |
| kitten-pico en-numbers-003 | 0.100 | 0.300 | 0.100 | v3 defect: "2 million 403,118" is corrupted to "2000000403118" |
| phonon-31m en-names-002 | 0.000 | 0.111 | 0.000 | qwen-0.6b capacity (proper noun); 1.7b fixes it |
| pocket en-names-001 | 0.200 | 0.300 | 0.300 | both ASRs struggle with proper nouns, qwen slightly worse |

The transcripts behind the top cases, in full, with the normalized form the scorer sees:

pocket en-phones-001, reference "Call +1 (415) 555-0132 or extension 4407 during office hours."

- whisper: "Call plus 1-415-555-0132 or extension 407 during office hours." (v3: `call plus 14155550132 or extension 407 during office hours`)
- qwen-0.6b: "Call plus one four fifteen five five five zero one through two or extension four hundred seven during office hours." (v3: `call plus 1 4 15 55501 through 2 or extension 407 during office hours`)
- qwen-1.7b: "Call plus one four fifteen five five five zero one three two or extension four hundred seven during office hours." (v3: `call plus 1 4 15 5550132 or extension 407 during office hours`)

Three separate things are stacked in this one utterance. The extension is "407" in both whisper and both qwen transcripts, while the reference is 4407, and whisper and qwen agree on it, so the audio itself does not contain "four thousand". That is a real synthesis error in pocket, and it is invisible in whisper's number (whisper writes digits and the digit string still differs, but the defect is not surfaced as a *synthesizer* problem). The "through two" in the 0.6b transcript is an ASR slip ("three" heard as "through") that 1.7b fixes, and it is real capacity. The remaining gap is pure format: qwen's digits `1 4 15 5550132` concatenate to `14155550132`, which is exactly the reference, but v3 keeps them as five tokens against the reference's one.

pocket en-numbers-003, reference "The population grew from 2,403,118 to 2,511,006 in one decade."

- whisper: "The population grew from 2,403,118 to 2,511,006 in one decade." (v3: `the population grew from 2403118 to 2511006 in 1 decade`, WER 0.0)
- qwen-0.6b: "The population grew from two thousand four hundred three thousand one hundred eighteen to two thousand five eleven thousand six in one decade."
- qwen-1.7b: identical to 0.6b.

Both qwen sizes produce the same spoken rendering, and that rendering is not a valid reading of the reference. The first group reads as 2,000 + 403,000 + 118 and the second as 2,000 + 11,000 + 6, so the spoken content is wrong, not just differently formatted. Two readings remain, and the difference matters for the gate.

Reading A, a real synthesis error: pocket's number expansion is broken, and whisper's digit output silently repairs it into the reference digits, which would make this a defect that the whisper lane hides and the qwen lane catches. Reading B, a qwen-family decoding slip: both qwen sizes drop "million" and "hundred" from the same audio. The evidence favors Reading A. The same two qwen models transcribe phonon's and piper's audio of the same reference correctly as "two million four hundred three thousand one hundred eighteen", so the qwen family is not dropping "million" in general. The duration fits Reading A as well: pocket's en-numbers-003 is 6.96 s against a piper-normalized expectation of 7.31 s, about 0.35 s short, which is roughly one missing "million", though the per-utterance rate spread in pocket's own runs is 0.70 to 1.15 of piper, so this is supporting evidence and not proof. The disambiguation is cheap and should be done: listen to `eval/runs/20261222T104540Z-pocket-bb76b2ac/audio/pocket-en-numbers-003.wav` (7 s) or run a third ASR (whisper-large-v3) on that one file.

piper en-phones-001, same reference as above.

- whisper: "Call plus 1-400-155-0132 or extension 4407 during office hours." (v3: `call plus 14001550132 or extension 4407 during office hours`, wrong digits, 0.111)
- qwen-0.6b: "Call plus one four hundred fifteen five hundred fifty five dash zero one three two, or extension four thousand four hundred seven during office hours." (v3: `call plus 1 415 555 dash 0132 or extension 4407 during office hours`)

Here qwen has the content right and whisper has it wrong (whisper produced `14001550132`), yet qwen scores 0.556 against whisper's 0.111 purely because of segmentation and the spoken "dash". This is the clearest single demonstration that the divergence is a normalization gap, not a capability difference.

phonon-31m en-numbers-002, reference "Pi is approximately 3.14159, not 3.15149."

- whisper: "P is approximately 3.1459, not 3.15149." (0.333, it heard 3.1459 too)
- qwen-0.6b: "P is approximately three point one thousand four hundred fifty nine, not three point one five one four nine." (v3: `p is approximately 3.1 thousand 459 not 3.15149`, 0.667)
- qwen-1.7b: "P is approximately 3.1459, not 3.15149." (0.333, identical to whisper)

Here 1.7b and whisper agree digit for digit, and 0.6b differs, so the digit slip ("three point one thousand four hundred fifty nine" for "three point one four five nine") is a 0.6b capacity problem. But note the format defect it exposes: v3 parses "three point one thousand four hundred fifty nine" as `3.1 thousand 459` instead of `3.1459`, so even a correct spoken decimal with an internal scale word is mishandled.

phonon-31m en-currency-001, reference "The invoice is $1,099.99, payable in euros at 1,023.40 or in yen."

- whisper: exact reference, 0.000.
- qwen-0.6b and qwen-1.7b: "The invoice is one thousand ninety-nine dollars and ninety-nine cents, payable in euros at one thousand twenty-three point forty or in yen." (v3: `the invoice is 1099.99 dollars payable in euros at 1023 point 40 or in yen`, 0.231)

The only difference is `1023 point 40` against `1023.4`. The spoken content is right, v3 does not parse it, and both qwen sizes are affected identically. Pure normalization gap, zero capacity component.

pocket en-currency-001, same reference.

- whisper: "The invoice is 1099999 payable in euros at 1,023.40 or in yen." (v3 `... is 1099999 payable ...`, 0.154, wrong digits)
- qwen-0.6b and qwen-1.7b: "The invoice is one thousand ninety nine nine nine nine nine, payable in euros at one thousand twenty three point forty or in yen." (v3 `... is 1099 9999 payable in euros at 1023 point 40 ...`, 0.385)

Both ASRs are wrong here and they are wrong differently, which is what a defective number reading looks like from two directions. The comparison gap between them is not a capacity statement.

phonon-31m en-names-001, reference "Saoirse Ronan and Chiwetel Ejiofor visited Nguyen's bakery in Albuquerque."

- whisper: "Sasswarsh, Ronan and Chiwetel EGO4 visited Nguyen's Bakery in Albuquerque." (0.300)
- qwen-0.6b: "Saswath, Ronan, and Chweitel E G O four visited Enguin's bakery in Albuquerque." (0.700)
- qwen-1.7b: "Saswath, Ronan, and Chiwetel Ejiofor visited Nguyen's bakery in Albirkirk." (0.200)

Whisper is also wrong on the names. qwen-0.6b is worse on names, 1.7b is better than whisper on the names and worse on "Albuquerque" ("Albirkirk"). This is a genuine capacity row and it is the strongest argument for the bigger model on the word channel.

kitten-pico en-numbers-003, reference "The population grew from 2,403,118 to 2,511,006 in one decade."

- qwen-0.6b: "The population grew from 2 million 403,118 to 2 million 511,006 inches one decade." (v3: `... from 2000000403118 to 2000000511006 ...`, 0.300)
- qwen-1.7b: "The population grew from two million four hundred and three thousand one hundred and eighteen to two million five hundred and eleven thousand and six inches one decade." (v3 correct, 0.100)

The 0.6b output is a legitimate reading of the audio but v3 destroys it: the adjacent written digit group rule merges `2000000` and `403118` into `2000000403118` because the pair totals 13 digits. A v3 defect, not a recognition error, and 1.7b avoids it only because it spells the number out.

## Part 4: the v3 normalization gaps that manufacture the divergence

Five defects, all reproduced with the harness normalizer (`ttseval.en_normalize_v3.normalize_english_v3`). Each one penalizes an ASR that spells numbers out, and each one hits the qwen lane much harder than the whisper lane, because whisper writes digits.

| id | defect | example input | v3 output | wanted |
|---|---|---|---|---|
| G1 | spoken digit runs are not merged into one digit string | "one four fifteen five five five zero one three two" | `1 4 15 5550132` | `14155550132` |
| G2 | spoken decimals with a hyphenated tens or an internal scale word do not parse | "one thousand twenty-three point forty" / "three point one thousand four hundred fifty nine" | `1023 point 40` / `3.1 thousand 459` | `1023.4` / `3.1459` |
| G3 | spoken numbers with a repeated scale word do not parse | "two thousand four hundred three thousand one hundred eighteen" | `2403 thousand 118` | `2403118` |
| G4 | abbreviation and its spoken expansion are not unified | "prof" versus "professor", "st" versus "saint", "ave" versus "avenue", "dr" versus "doctor" | kept apart | unified |
| G5 | the adjacent written digit group rule corrupts a scaled number | "2 million 403,118" | `2000000403118` | `2403118` |

How many qwen hypotheses each defect touches: G1 16 of 80 (0.6b) and 10 of 80 (1.7b), G2 2 and 2, G3 1 and 1, G5 1 (kitten-pico en-numbers-003, 0.6b only). G4 is symmetric, it inflates both backends, and it does not create divergence, but it does inflate absolute WER in the abbreviations category for both.

The cost of G1, measured. The script simulates a v4 rule that merges adjacent integer numeric tokens into one digit string on both sides, then re-scores. This is a simulation inside the analysis script, not a change to v3.

| category | whisper | qwen-0.6b | qwen-0.6b with simulated v4 | qwen-1.7b | qwen-1.7b with simulated v4 |
|---|---|---|---|---|---|
| phones | 0.1111 | 0.3778 | 0.1778 | 0.2778 | 0.0556 |
| numbers | 0.0578 | 0.1378 | 0.1311 | 0.1139 | 0.1056 |
| currency | 0.0308 | 0.1538 | 0.1538 | 0.1538 | 0.1538 |
| overall macro | 0.1096 | 0.1437 | 0.1326 | 0.1190 | 0.1113 |

The whisper columns for the category rows are the 100-utterance set (five models) for the 0.6b columns and the 80-utterance set (four models, no piper) for the 1.7b columns. On the 80-utterance set whisper's macro is 0.1119 and its currency category is 0.0385; nothing else moves materially between the two sets.

The phones column is the headline. qwen-1.7b with the merge rule scores 0.0556 on phones against whisper's 0.1111, meaning the qwen lane would be the better backend there, and the remaining whisper error is the real synthesis defect. The currency column does not move, because that gap is G2, not G1.

Practical consequence for the gate: the phones and currency categories are where the qwen lane looks bad, and those are precisely the categories where the underlying synthesis defects are small (one pocket extension error). If a future milestone sets `max_category_error` on the worse ASR, the current v3 numbers would fail models on formatting rather than on synthesis.

## Part 5: real synthesis errors, and the one whisper misses entirely

This is the part that justifies keeping a second, harsher ASR family in the lane.

pocket en-phones-001, the extension. The reference is "extension 4407". Whisper transcribes "extension 407", qwen-0.6b transcribes "extension four hundred seven", qwen-1.7b transcribes "extension four hundred seven". Two independent ASR families agree on 407, so the audio does not contain "four thousand". That is a real pocket synthesis defect. Both lanes see it, but they hide it differently: whisper writes it as a clean digit string `407`, which a reader can mistake for a transcription slip, while qwen spells it out and makes the missing "four thousand" visible. This is the case where the second family earns its place even though the number is the same on both sides.

pocket en-numbers-003, the seven digit population figure. Under Reading A above, this is a second pocket defect that whisper papers over: whisper writes `2,403,118`, exactly the reference, so whisper scores 0.000 on an utterance whose audio does not contain the reference reading. If Reading A holds, the whisper lane alone would report pocket as nearly perfect on numbers while the synthesizer is wrong.

The same pattern appears at pocket en-currency-001, where both families produce wrong digit strings for "$1,099.99" and disagree with each other.

Phonon-31m is the control case. Its qwen transcripts of the same references are correct ("two million four hundred three thousand one hundred eighteen"), its whisper rows are correct, and its divergence from whisper is a proper-noun and digit-slip story. So the pipeline is not systematically manufacturing these defects; it is finding them.

## Part 6: GPU cost of 1.7b versus 0.6b

From `ops/kaggle/asr-lane/out-models/timing.json` and the kernel log (Tesla T4, 15.6 GB, torch 2.11.0+cu130, float16, `max_inference_batch_size=1`):

| quantity | qwen-0.6b | qwen-1.7b |
|---|---|---|
| inference seconds, 80 utterances | 112.9 | 111.3 |
| mean seconds per utterance | 1.411 | 1.391 |
| model load including download, seconds | 17.4 | 28.0 |
| weight bytes (fp16) | about 1.2 GB | about 3.4 GB |

The inference cost of the two sizes is the same within measurement noise. Over the 80 paired utterances the median per-utterance difference is +0.017 s, with the 1.7b faster on some utterances and slower on others. The whole kernel push (both sizes, four models, 160 utterances) took 371.5 s of wall time on the T4.

This contradicts the earlier note in `docs/research/2026-12-22-kaggle-asr-lane.md` that 1.7b "roughly doubles weight-download and inference time". The download part is right (3.4 GB against 1.2 GB, and the load step takes 10.6 s longer). The inference part is wrong as measured. The likely explanation is that at batch size 1 with 5 to 10 s clips the run is latency-bound rather than FLOP-bound, so a 3x larger decoder costs almost nothing per utterance. That is an explanation, not a guarantee: it should be re-measured on longer audio or with batching before it is used for planning, and it is one measurement with no repeats.

For the gate lane this means the marginal cost of running 1.7b instead of 0.6b is roughly 11 s of extra load time per kernel push plus about 2.2 GB of extra download, and no meaningful extra inference time at this corpus scale. The 5-language extrapolation in the same note (about 110 utterances per model) scales the inference part linearly, so the parity should hold there as well, but that is a projection.

## Verdict and recommended next steps

1. Keep the gate lane as two independent ASR families and keep gating on the worse of the two. Do not relax it to whisper alone. On pocket en-numbers-003 the whisper transcript is a perfect match for the reference while the qwen lane reports 0.500, so a whisper-only lane would report pocket as nearly perfect on numbers, and the pocket extension defect is only legible as a synthesis defect in the qwen family's spelling.
2. Do not switch the qwen member from 0.6b to 1.7b as a way to lower the current numbers. The 0.6b excess is 12 number errors and 0 word errors over whisper, and 1.7b does not touch the two categories where the excess lives (currency is identical at 0.1538 for both sizes, phones only partly). A swap buys a new kernel push, a mixed lane for piper, and a different number that still measures formatting rather than synthesis.
3. Land normalization v4 before any numeric WER ceiling is enforced on the qwen lane. The v4 candidates are G1 (merge spoken digit runs), G2 (parse spoken decimals that contain a tens or a scale word), G3 (parse spoken numbers with a repeated scale word), G4 (fold abbreviation and expansion pairs), and G5 (stop the adjacent written digit group rule from eating a scaled number). This is a normalization change and per `AGENTS.md` rule 4 it needs its own migration note in `docs/`. The simulated G1 rule alone takes qwen-0.6b phones from 0.3778 to 0.1778 and qwen-1.7b phones to 0.0556.
4. After v4, prefer qwen-1.7b for the lane, because the marginal GPU cost is measured as essentially zero and it is strictly better on the word channel (43 against whisper's 54 word errors on the 80 utterances it covers, versus 0.6b's 72 against 73 on 100). Ingest the 1.7b transcripts through `ttseval ingest-asr` so the rows come from the harness path, and keep the 0.6b rows as history rather than as a second gate input.
5. Resolve the one open item that this analysis cannot settle: listen to `eval/runs/20261222T104540Z-pocket-bb76b2ac/audio/pocket-en-numbers-003.wav` or put a third ASR on it, to decide whether pocket's seven digit number reading is a synthesis defect or a qwen-family decoding slip. The answer changes what the qwen lane is for: if it is a synthesis defect, the current lane is already catching real defects and should stay harsh; if it is a qwen slip, the lane should prefer 1.7b.

## Caveats

Sample size is 100 English utterances (20 per model, 13 categories). The category means rest on one to three utterances each, so per-category numbers are indicative and the ranking of close categories is weak.

The bucketing is analysis logic in a script, not harness logic. It was checked by hand against the transcripts for every case listed in Part 3, but it is a heuristic.

Whisper ran locally on the Mac and qwen ran on the T4, so any systematic audio-preprocessing difference between the two lanes is inside these numbers.

The 1.7b lane has no piper artifact, so every 1.7b figure here covers four models and 80 utterances, while every 0.6b figure covers five models and 100 utterances. The corpus-level comparison in Part 1 is per model, so it is unaffected, but the aggregate error counts in Part 2 are not directly comparable between the two sizes.
