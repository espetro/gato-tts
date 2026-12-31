# Normalization v5 for Catalan, Galician and Polish

Date: 2026-12-28. Companion to `docs/normalization-v5-migration.md`, which covers the original v5 landing for es, fr, de and ko.

## What changes

Catalan (`ca`), Galician (`gl`) and Polish (`pl`) were previously scored through v4, which lowercases and strips punctuation but leaves every number as written. They now have their own v5 normalizer modules and their own spoken-number folds, so spelled-out numbers become digits on both the reference and the hypothesis.

The new modules are `eval/ttseval/ca_normalize_v2.py`, `eval/ttseval/gl_normalize_v2.py` and `eval/ttseval/pl_normalize_v2.py`. The folds live in `eval/ttseval/ml_spoken_numbers_v1.py` as `fold_ca`, `fold_gl` and `fold_pl`.

v5 changes format only. A number with a wrong or missing word still scores as an error, exactly as for es, fr, de and ko.

What each language folds:

- Catalan: cardinals to 10^9 with the Catalan scale words `mil` and `milió`, decimals after `coma`, ordinals to 100 in the `primer` to `centè` forms plus the composed forms, and the masculine and feminine digit abbreviations (`1r`, `2n`, `3r`, `4t`, `1ra`, `2na`, `3ra`, `4ta`, `1er`, `2on`, `3er`, `4rt`).
- Galician: cardinals to 10^9 with `mil` and `millón`, decimals after `coma`, ordinals to 100, and the digit abbreviations `1.º`, `1º`, `2ª`.
- Polish: cardinals to 10^12 with `tysiąc`/`tysiące`/`tysięcy`, `milion`/`miliony`/`milionów` and `miliard`/`miliardy`/`miliardów`, decimals after `przecinek`, ordinals 1 to 20 in the short nominative forms, and the digit abbreviations `1.` before an ordinal noun.

## Verbalizers

The runtime ships TypeScript verbalizers for ca, gl and pl (`runtime/web/src/verbalize/ca.ts`, `gl.ts`, `pl.ts`). They exist because the released Kitten Pico packs pass digits through to the ONNX decoder, which has no phoneme for them, so a raw pack silently drops every digit. The `verb:pack:<lang>` synthesizer spec verbalizes the input through the committed TypeScript module before synthesis, so the pack speaks numbers as words.

The verbalizer is code, not weights. It adds no bytes to the under-10MB pack budget. The per-language brotli sizes are ca 3119, gl 2891 and pl 2833 bytes.

Each verbalizer is the inverse of its scoring-side fold: the words it produces must read back to the same digits. `runtime/web/test/verbalize.test.mjs` checks this with an independently written parser per language, and `eval/tests/fixtures/verbalize_golden.json` pins the exact output for the hardtext suites plus extra cases.

## Rules that need saying out loud

- Articles never fold alone. `un`, `una`, `u` in Catalan, `un`, `unha` in Galician and `jeden`, `jedna` in Polish are words, not the number one. They fold when they are part of a larger group, so `un milió` is 1000000 and `jeden tysiąc` is 1000.
- Hyphenated Catalan compounds are split before folding. `vint-i-dos` is 22 and `dos-cents` is 200. The split happens on the hyphen in the normalizer, so `parse_number` sees the parts.
- `segon` and `segunda` in Catalan are time units when a number precedes them, so `dos segon` is "two seconds" and not the second ordinal. The same rule holds for `segundo` in Galician and `drugi` in Polish.
- Ordinals carry the `o` token kind, not `n`. They normalize to `1°` in the text, matching the existing es, fr, de and ko behaviour.
- Polish has no `i` conjunction between tens and units. `dwadzieścia jeden` is 21 with a bare space. Catalan and Galician need `i` and `e` respectively.
- A bare million or billion word folds only when a number group precedes it in Polish. `milion` alone means 1000000 and `miliard` alone means 1000000000. The Catalan and Galician engines keep the bare `mil` rule that already existed for other languages.
- Catalan hundreds agree in gender. `dos-cents` is masculine and `dos-centes` is feminine; both fold to 200.
- Galician and Catalan spellings accept the RAG forms and the older forms alike. `cero` and `zero`, `cinco` and `cinc`, `cen` and `cent`, `dezanove` and `dezenove`, and the feminine hundreds (`douscentas`, `cincentas`) all fold.
- Galician and Catalan clock times drop the conjunction between the hour and the minute, so `ás nove e corenta e cinco` reads as the written `9:45`. Without the article the conjunction stays, because the two numbers are genuinely ambiguous.
- Polish scale abbreviations expand on both sides. `31 tys.` is 31000, `5 mln` is 5000000 and `2 mld` is 2000000000. A fractional prefix scales too: `1,5 mln` is 1500000, which is what the verbalizer says (`milion pięćset tysięcy`).

## Scoring artifacts, not verbalizer bugs

The scoring contract keeps the reference in the form the user typed. Only the synthesis input is verbalized. This is deliberate (see `docs/research/2026-12-23-verbalizer-integration-design.md`) and it produces three artifacts that a per-category report must separate from real regressions.

- URLs and emails. The reference keeps `https://przyklad.pl/...`, the hypothesis spells the address out letter by letter. The two can never match, so a correct verbalizer makes the url and email categories worse. This is expected and must not be read as a quality regression.
- Phone digit runs. The ASR transcribes a spoken phone number as separate digit tokens because the model pauses between groups. The reference keeps the digits joined. The gap is on the ASR side and is the same in every language.
- Long number sequences in Galician. The ASR re-emits a spoken million-scale number as a decimal (`2,4 mil centos...`), so the fold sees a different value than the words carry. This is an ASR limitation with long number strings, not a verbalizer error.

Report verbalizer quality per category, never as one mean. A mean hides large real gains in the number, ordinal, date and currency categories behind the url and email artifacts.

## What is not handled

- Composed Polish ordinals above 20 (`dwudziesty pierwszy`) and non-nominative forms (`pierwszego`, `pierwszym`, `dwoma milionami`) stay as words and keep scoring as errors. The verbalizer produces the nominative after a preposition (`z dwa miliony`) because the fold only accepts nominative forms. Standard Polish would use the instrumental. Fixing this needs a coordinated verbalizer and fold change.
- `i pół` and `pół` in Polish are not folded. The decimal separator is only `przecinek`.
- Galician and Catalan ordinals above 100 are not folded.
- The Catalan `4t` form is ambiguous with a unit suffix in some contexts. The normalizer only folds it when the token is followed by a non-word character, so `4t de gener` folds and `4 tasses` does not.
- A Polish scale word after another scale word is an orphan, not a bare million. `dwa miliony miliony` keeps the second `miliony` visible.

## Effect on stored rows

There were no ca, gl or pl rows in the database before this change, because no suite, normalizer or ASR lane covered these languages. The first ca, gl and pl rows were produced by the matrix runs of 2026-12-28 and are v5 rows by construction.

The billion support added to `fold_numbers` is behind a new optional `billion` field on `NumberLang`, which defaults to empty. Only Polish sets it, so no es, fr, de, ko, ca or gl row changes. The Catalan `centes` acceptance and the Galician clock-time rule are additive widenings of the same folds; they only affect ca and gl rows, and only in the direction of reading a correct verbalization correctly.

The Polish `tys`/`mln`/`mld` pre-substitutions are new and change only Polish rows. They exist so a written scale abbreviation and its spoken expansion normalize to the same value.

## What v5 invalidates

- Do not compare a v4 value with a v5 value for ca, gl or pl. Since there are no v4 rows, this cannot bite in practice, but the rule stands.
- The m0 gate lists `en`, `es`, `ko`, `fr` and `de` as its expected languages. Adding ca, gl and pl to the gate is a separate change and has not been made. The new languages are measured, but they are not yet gate-participating.

## Verification

- `eval/tests/test_normalize_ca.py`, `eval/tests/test_normalize_gl.py` and `eval/tests/test_normalize_pl.py` pin the folds against fixture files in `eval/tests/fixtures/` and against rules the fixtures do not cover, including the feminine hundreds, the billion scale and the clock-time rule.
- `eval/tests/test_new_lang_suites.py` pins the suite files, the suite sizes, the categories and the v5 dispatch for the three languages.
- `runtime/web/test/verbalize.test.mjs` pins the verbalizers with an independent parser per language, a locale-grouping round trip, and a built-output parity check. 16 tests, all passing.
- `eval/tests/test_verbalize_bridge.py` pins the node bridge against the golden file.
- A reference-versus-verbalizer consistency check runs `normalize(text)` and `normalize(verbalize(text))` over every suite utterance. All plain-suite utterances and all hardtext utterances except the url, email and phone artifacts agree.

## One check is still open

The Catalan and Galician folds were written by the same pass that wrote the normalizers. An independent review of the fold tables against the official number-naming rules for both languages has not happened yet.
