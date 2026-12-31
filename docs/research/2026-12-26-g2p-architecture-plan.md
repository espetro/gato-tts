# Text-to-phoneme engine: architecture and scaling plan

Status: step 1 is built for Spanish and Catalan and passes its gate apart from the differences listed there (branch `feat/g2p-packs`, not merged). The rest is a plan.

## Goal

One small MIT/Apache engine that turns text into phonemes for every language we want to speak, with each language as a data file. It should be at least as accurate as espeak-ng on sentences checked by native speakers, language by language. Matching espeak-ng's count of 100+ languages is not a goal.

## What we have today

Three separate pieces: `runtime/web/src/g2p/` (English, JavaScript), `training/ipa.py` (Spanish, Python) and `training/ipa_ca.py` (Catalan, Python). Each new language is a new program, and the Python ones cannot run in the browser.

## Measurements, 2026-12-26

Spanish, tinyg2p's public benchmark, 10,443 words in sentences, percentage of words wrong including stress: ours 1.87, espeak-ng 1.76 (both run here), tinyg2p 0.65 (built and run here from commit d27a959; it publishes 0.61). In the 45 errors sampled, most of ours are foreign names and acronyms.

Catalan, 1,000 held-out words, percentage wrong, phonemes only. The answer key is Wiktionary, Central or Balearic accepted, and it has no stress marks. Sampling error is roughly plus or minus 2 points, so gaps of about 2 points or less, such as 7.1 against 8.4, are not reliable.

| System | Wrong |
|---|---|
| Learned from 2,000 words | 21.2 |
| Learned from 8,000 words | 16.1 |
| Learned from 2,000 words, told where the stress falls | 12.0 |
| Learned from 8,000 words, told where the stress falls | 9.7 |
| Our hand-written rules | 8.4 |
| Hand-written rules corrected by a model trained on 8,000 words | 7.1 |
| espeak-ng | 5.5 |

Other languages: a small per-letter model (CRF) trained on Wiktionary words, percentage of held-out words wrong. No rules and no stress. Up to 1,000 test words, split so that words sharing their first four letters stay on one side. This measures how far spelling alone goes, and is not a product score.

| Language | 500 words | 2,000 words | Most words tried |
|---|---|---|---|
| Spanish | 5.7 | 2.3 | 1.2 (8,000) |
| Polish | 19.8 | 5.1 | 2.6 (8,000) |
| Basque | 8.7 | 5.4 | 4.4 (8,000) |
| Filipino | 12.4 | 8.0 | 8.1 (8,000) |
| Korean, split into letters | 19.9 | 11.6 | not run |
| Greek | 25.4 | 15.3 | 11.7 (8,000) |
| Vietnamese | 67.0 | 33.6 | 15.4 (4,894) |
| Malayalam | 56.1 | 30.8 | 20.6 (8,000) |
| Dutch | 51.9 | 36.6 | 24.4 (8,000) |
| Indonesian | 34.2 | 32.0 | 27.0 (8,000) |
| Galician | 47.5 | 43.4 | 40.5 (7,154) |
| Sicilian | 46.0 | 45.3 (1,236) | no more data |
| Urdu | 69.3 | 62.5 | 57.3 (5,594) |
| Arabic | 72.7 | 65.6 | stopped |
| Thai | 86.7 | 68.4 | stopped |
| Hebrew | 81.7 | 81.7 | not enough data |

Mandarin was not measured. Galician is probably a data problem (mixed transcription styles), not a hard language; not confirmed.

Limits of this data: none of the lists has stress marks. In the entries opened by hand, Wiktionary generates Catalan, Galician, Basque and Filipino pronunciations from a rule template, so agreement with it is not proof of correctness.

## What the measurements and papers say

1. Stress needs its own step. It cut Catalan errors by about 40% at both sizes. The Filipino paper (2609.09974) finds the same split: phonemes are easy and stress is where most errors remain.
2. For regular spelling, rules beat thousands of dictionary words. Learning helps as a correction on top, and exceptions close the rest.
3. Hebrew, Arabic, Urdu and Thai do not improve enough with more words. Their spelling leaves out vowels or word boundaries, so they need an extra stage that restores them.
4. Small per-language models hold up against one big one. LatPhon (2509.03300) reports 3.5% phoneme error for a 30 MB joint model and 3.2% for per-language finite-state models.
5. Large models belong offline. Fast, Not Fancy (2505.12973) uses rich offline data to build fast rules for ambiguous words. Language models should pick between known pronunciations, not write IPA: 2612.22457 reports 39.9% average accuracy.

## Design

Engine (one implementation, no language names in its code). Each stage is optional and switched on by the language pack:

1. Clean up text and read out numbers, dates and units (existing verbaliser work).
2. Split words (needed for Thai and Mandarin).
3. Restore what spelling hides (vowels for Hebrew, Arabic and Urdu; tones and stress where not written).
4. Look up exceptions: names, loanwords, acronyms, irregular words.
5. Apply spelling rules, with stress as an explicit step.
6. Apply a small learned correction, only if it beats the rules on the test set.
7. Choose between readings of ambiguous words from context.
8. Join words: linking, voicing, tone changes.
9. Convert to the symbol set of the chosen voice model (ours, Kitten).

Language pack: one directory of plain data (`pack.toml` for language, dialect, stages and symbols; rules; exceptions; tests; sources with licences), compiled to one binary file. Every rule carries example words that run as tests, an idea taken from eDeng.

Rules that keep it scalable:

- Internal symbols are append-only. A voice model records the pack version and hash it was trained with and refuses another, because a student learns its converter's habits, including the mistakes.
- Packs can inherit: Valencian from Catalan, Malay from Indonesian, Latin American from European Spanish.
- Every result says which stage produced it, so errors can be traced and uncertain words listed for review.
- The build fails if a source has no licence row, or is GPL, NC or SA.
- Proposed size budget per pack, compressed: 100 kB for regular spelling, 500 kB for irregular, 1.5 MB for Mandarin, Thai, Hebrew and Arabic. tinyg2p's published packs run from 46 to 635 kB, with Japanese at 1.4 MB.

## Engine: build on tinyg2p

tinyg2p (MIT, Rust, 11,400 lines) already has most of the stages above: numbers, exceptions, stress as an explicit choice, a learned per-letter model, ambiguous words, compounds, joining words, and word splitting for Mandarin, Cantonese and Japanese. A language is one data file, and the engine reads any file that follows its format.

Tested on 2026-12-26: a hand-written 2 kB Catalan file, with no training and no engine change, loaded and read "casa rosa gener cel" as `ˈkazə ˈrozə ˈʒenəɾ ˈsel`. Spelling rules can be written as weights on letter contexts, so hand rules and learned corrections share one mechanism. This shows the format fits. It does not show that all our Catalan rules fit.

What it lacks:

- No tool that makes language files. The training code is not published. We write this part.
- No documented sources for its own language data, so we do not ship its language files.
- No stable format. The npm release 0.2.0 refuses files made for the current source, so we pin a commit and build the WASM ourselves.
- No public way to load a custom file from its Python package. The npm package has one (`fromBytes`).
- No vowel restoration for Hebrew, Arabic and Urdu. Thai is unchecked.
- It has had one main author and is about a month old.

Decision: use the engine unchanged at a pinned commit, with its MIT notice. Keep our source files (`pack.toml`, rules, exceptions, tests) in our own format and compile them to its format, so the engine can be replaced without touching a language. Offer missing features upstream first. Fork only if a needed change is refused or the project stops.

## Language: TypeScript for everything we write

The pack compiler, the text clean-up, the symbol mapping and the browser runtime are TypeScript. The number reader in `runtime/web/src/verbalize/` already is. Model training stays in Python, because it uses PyTorch and is not shipped. Rust stays inside the pinned engine and one small file around it, which cleans up the text: it has to be in the WASM file for Node and Python to share it. Users install a package, and language authors edit data files.

Test: the 157-line Spanish converter, 505 lines of text, compared byte for byte with the Python original.

| Candidate | Result | Verdict |
|---|---|---|
| TypeScript, run directly | Identical in Node and Bun, 19 ms (Python: 69 ms), 1.4 kB compressed | Chosen |
| TypeScript through scriptc 0.6.0 | Identical as a native program (22 ms) and as WASM called from Node (29 ms) and from Python (66 ms); WASM is 156 kB compressed | Use when Python must call our TypeScript |
| Python through pyscriptc | It builds WASM programs. Release 0.13.1 splits accented letters into bytes in regular expressions, and `isascii` and `isalpha` crash its WASM build. Both are fixed in open pull requests ([2577](https://github.com/sigilco/pyscriptc/pull/2577), [2578](https://github.com/sigilco/pyscriptc/pull/2578)); with both applied, the converter with its regular expressions is identical to CPython on all 505 lines as WASM (161 kB compressed). One set built at start-up still had to be rewritten. What is missing is WASM a web page can call as a function: the library build for WASM fails because it also compiles the process runtime, which needs `execvp` | Not used yet. Look again once the two fixes are merged and the library build works for WASM |
| Blood | Not tested. Two weeks old; its README says not to use it in production; it is a new Rust-like language, so nobody knows it yet | Rejected |
| zerolang | Not tested. Its README calls it tools for writing machine code, not a programming language | Rejected |
| Rust for our own code too | Works, and tinyg2p proves it | Fallback if we fork the engine |

The case against this choice:

- It is still two languages while the engine is Rust. Porting 11,400 lines first would delay the product, and the port would have to match every reading. If we fork later, porting to TypeScript through scriptc is the alternative to maintaining Rust, and the pack format makes the swap possible.
- scriptc is experimental, and one 157-line file is a small test. The fallback is strong: the same source runs in Node, Bun and browsers without it.
- The engine's WASM is 333 kB compressed (npm 0.2.0), against 1.4 kB for the Spanish rules alone. It is shared by all languages and still small beside a 10 MB voice model.

## Data and licences

ShareAlike is banned like GPL (maintainer, 2026-12-26): never in packs, training or anything we ship. That covers Wiktionary, WikiPron and FestCat. Such sources may only score finished work from outside the repo, and rule authors do not read their entries while writing rules.

One case to settle: `training/ipa_ca.py` was tuned while looking at half of the WikiPron Catalan list. No entries were copied, but it was done before this rule. Decided 2026-12-26: keep the converter, and base future Catalan changes on reference grammars, permissive sources and native speakers.

Allowed: our own rules, words confirmed by native speakers, and CC0, public-domain, permissive or (with attribution) CC-BY sources.

## Automatic checkers

espeak-ng (GPL) and tinyg2p run as separate programs during development and never ship. They read the same text as our converter, and every word where they disagree goes on a review list. The list says "look here". The fix comes from an allowed source, never from the checker's answer, because copying those answers would build a dictionary out of a GPL tool.

Measured on the Spanish benchmark, where our converter gets 195 of 10,443 words wrong (repeated words counted each time):

| Checker | Words flagged | Our errors caught | Flags that were our errors |
|---|---|---|---|
| espeak-ng | 312 | 90 of 195 | 29% |
| tinyg2p | 168 | 160 of 195 | 95% |
| Either one | 391 | 164 of 195 | 42% |

Most of the false flags sampled from espeak-ng are the light stress it puts on words like "para" and "como"; ignoring that mark should shorten the list. It misses names that both programs read as Spanish, such as "Anne". tinyg2p comes from the same author as the benchmark, so its figure may be flattering, and it covers only Spanish, Korean and Mandarin of our planned languages. For the rest espeak-ng is the main checker where it has the language.

A checker cannot prove we are better than espeak-ng, since matching it is the best possible score. That claim still needs answers checked by people.

## Language order

| Group | Languages | Work |
|---|---|---|
| 1. Rules and exceptions | Spanish, Catalan, Basque, Galician, Polish, Greek, Indonesian/Malay, Korean | One pack each, no new engine stage |
| 2. Bigger dictionary or extra step | Filipino (stress), Dutch, Vietnamese (syllable table and tones), Malayalam, Sicilian (little data) | Mostly data work |
| 3. New engine stage | Mandarin, Thai (word splitting), Arabic, Hebrew, Urdu (missing vowels) | One stage each, then packs |

English moves in once the misaki dictionary licence is settled. French and German follow.

## Steps and gates

1. Freeze today's Spanish and Catalan output as test files. Write the pack compiler in TypeScript and move both languages into packs for the pinned tinyg2p engine. Gate: identical output after symbol mapping, in Node and in Python, from the same WASM file. If the rules do not fit its format, stop and decide between a fork and our own TypeScript engine. Result 2026-12-26: the rules fit, no fork needed. Node and Python gave the same output on every input. Against the Python converters, 5 of 7,112 Spanish and 22 of 68,506 Catalan inputs (sentences and single words) differ: Roman numerals with three equal letters, `-vos`, where the Python converter leaves a `v` that is not one of its phones, a one-letter word before a voiced sound, and one made-up line with unusual accents. Compressed sizes: engine 541 kB, Spanish 2.9 kB, Catalan 15.3 kB.
2. Add exceptions for names, loanwords and acronyms. Gate: Spanish below espeak-ng's 1.76 on the same benchmark, then below 1.0.
3. Build a native-checked test for Catalan: at least 1,000 words in sentences, marked by someone who cannot see which system wrote what. Gate: no worse than espeak-ng, stress included.
4. Add Galician and Basque by pack only. Gate: no engine code changes. If one is needed, the design is wrong and gets fixed here.
5. Add Filipino to prove the stress and ambiguity stages, then Mandarin to prove word splitting, then Hebrew or Arabic to prove vowel restoration.
6. Publish as a standalone library once four languages pass.

We claim to rival espeak-ng only for languages that passed their native-checked gate.

## Risks

- Hand-written rules can be tuned to the test. Keep a sealed test set that rule authors never see.
- Native review is the bottleneck for scaling, not the engine. Automatic checkers cut it down to the words they flag, but miss errors they share with us.
- The clean-data rule costs accuracy or labour in group 2, where dictionaries matter most.
- tinyg2p may reach our languages first. Its benchmark tells us when. If its author documents the data sources, its packs become an option.

## Open questions

1. Decided 2026-12-26: ShareAlike is banned, separate packs included.
2. Decided 2026-12-26: automatic checkers do the routine checking. Still open: who can check the words they flag, and the final test, in Spanish and Catalan?
3. Standalone library or part of tiny-tts? Default: built here as a separate package, split out at step 6.
4. May we contact tinyg2p's author about data sources, training code and format stability? Default: no contact until approved.
5. Which dialects come first? Default: Castilian Spanish, Central Catalan, standard Basque.

Test scripts and raw data are outside the repo, in `/Volumes/KeVagiBe/agents/cache/tiny-tts/g2p-lab/`.
