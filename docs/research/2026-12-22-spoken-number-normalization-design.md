# Spoken-number normalization for es, fr, de, ko: design

Date: 2026-12-22. Design only: nothing in `eval/` changed. Resolves the caveat in `2026-12-22-multilingual-dual-asr.md` that worse-of-two cannot gate es/fr/de/ko while one ASR lane spells numbers out.

## Summary

Add a words-to-digits fold as a new normalization epoch, v5, applied to reference and hypothesis alike. It runs on tokens, after the existing number-format handling, and it only composes well-formed number expressions. A malformed or incomplete number stays as words and keeps scoring as an error. English stays byte-identical to v4. Before any of this gates anything, the harness needs a way to re-score rows from the database, because `rescore` cannot reach many of the existing ones.

## 1. What the two lanes emit today

Source: `eval/db/results.jsonl`, v4 rows unless noted. Run ids are shortened to the time and model: `173200Z-piper` means `20261222T173200Z-piper-29beecd1`.

faster-whisper-small writes digits in most clips. qwen3-asr-0.6b mostly writes words. Neither is consistent, and both sometimes mix the two.

| lang | run, utterance, lane | reference fragment | hypothesis fragment |
| --- | --- | --- | --- |
| es | `173200Z-piper`, numbers-002, qwen | `de 2.403.118 a 2.511.006` | `de dos millones cuatrocientos tres mil ciento dieciocho a dos millones quinientos once mil seis` |
| es | `174554Z-kitten-nano`, numbers-002, qwen | same | `de 2 millones 403 mil 118 a 2 millones 511 mil 6` |
| es | `174554Z-kitten-pico`, currency-001, qwen | `1.099,99 euros` | `mil noventa y nueve coma noventa y nueve euros` |
| es | `174554Z-kitten-pico`, numbers-002, whisper (row labelled v1) | `2.403.118` | `2.403.118` |
| fr | `173238Z-piper`, numbers-001, qwen | `1 247 articles à 38,5 euros` | `mille deux cent quarante-sept articles à trente-huit virgule cinq euros` |
| fr | `173238Z-piper`, dates-001, qwen | `le 3 mars 2027 à 9 h 45` | `le trois mars deux mille vingt et cinq à neuf h quarante-cinq` |
| fr | `173238Z-piper`, abbrev-001, qwen | `vers 17 h` | `vers dix sept h` |
| de | `173319Z-piper`, numbers-001, qwen | `1.247 Artikel zu je 38,5 Euro` | `eintausendzweihundertsiebenundvierzig Artikel zu je achtunddreißig Komma fünf Euro` |
| de | `174715Z-kitten-pico`, numbers-002, qwen | `von 2.403.118 auf 2.511.006` | `von zwei Millionen vierhundertdreitausendeinhundertachtzehn auf zwei Millionen fünfhundertelftausendsechs` |
| de | `173319Z-piper`, phones-001, qwen | `+49 30 555 0132` | `plus neun und vierzig dreißigtausend fünfhundertfünf und fünfzig Null eins drei zwei` |
| ko | `185516Z-melotts`, dates-002, qwen | `1999년 12월 25일` | `천구백구십구 년 십이 월 이십오 일` |
| ko | `192954Z-qwen3-tts-0.6b`, numbers-001, qwen 1.7b | `1,247개`, `38.5` | `천이백사십칠 개`, `삼십팔점오` |

The mismatch also runs the other way, because several references contain number words. `es-longform-001` has `A las nueve, diecisiete testigos` and whisper on `213609Z-piper` wrote `A las 9 y 17 testigos`. `ko-longform-001` has `아홉 시`, `열일곱 명`, `사십 년`; whisper writes `9시`, `17명`, `40년`, while qwen keeps the words.

### Why it hurts

WER counts token edits. v4 turns `1.247` into one token, and the spoken Spanish form is five tokens, so a correct reading costs one substitution and four insertions. In es-numbers-001 the reference is 10 tokens and has two numbers, so `174554Z-kitten-nano` scores exactly 1.000 on a transcript with no wrong word. German compounds cost one substitution per number, unless the ASR splits them.

CER (ko) strips spaces and counts characters. `1999` against `천구백구십구` is six edits on four reference characters. ko-dates-002 scores 0.500 with nothing misheard.

### Size of the effect

These are real hypotheses with only the number words replaced by digits by hand, then scored with `ttseval.score.error_rate` at v4. Nothing was written to the database. They are design estimates and not results.

| run, utterance, lane | stored v4 | hand-folded | what remains |
| --- | --- | --- | --- |
| `174554Z-kitten-nano`, es-numbers-001, qwen | 1.000 | 0.000 | nothing |
| `173200Z-piper`, es-numbers-001, qwen | 1.500 | 0.500 | `El dota de`, `lo dele`: real |
| `173200Z-piper`, es-numbers-002, qwen | 1.300 | 0.000 | nothing |
| `174554Z-kitten-pico`, es-currency-001, qwen | 0.667 | 0.000 | nothing |
| `173238Z-piper`, fr-numbers-001, qwen | 0.900 | 0.000 | nothing |
| `173238Z-piper`, fr-numbers-002, qwen | 1.333 | 0.083 | piper said `six cent onze mille` (611,006 for 511,006): real |
| `173319Z-piper`, de-numbers-001, qwen | 0.444 | 0.000 | nothing |
| `174715Z-kitten-pico`, de-dates-001, qwen | 0.455 | 0.182 | `Uhr` position (time rule, below) and a second `Uhr` |
| `185516Z-melotts`, ko-dates-002, qwen | 0.500 | 0.000 | nothing |
| `192954Z-qwen3-tts-0.6b`, ko-numbers-001, qwen 1.7b | 0.500 | 0.000 | nothing |

Mean error over v4 utterance rows from runs that have both whisper-small and qwen 0.6b, split by whether the reference contains a digit:

| lang | no digits: whisper / qwen | digits: whisper / qwen |
| --- | --- | --- |
| es | 0.265 / 0.235 | 0.414 / 0.726 |
| fr | 0.206 / 0.200 | 0.393 / 0.446 |
| de | 0.181 / 0.175 | 0.387 / 0.505 |
| ko | 0.243 / 0.212 | 0.151 / 0.276 |

The lanes agree closely without digits and split apart with them. Not all of the gap is format: whisper pattern-completes digit strings, as `2026-12-22-pocket-numbers-adjudication.md` showed for English. The fold removes the format share and leaves the two lanes disagreeing only where one of them heard something different.

## 2. The fold

### Direction: words to digits

Digits-to-words (verbalizing both sides) needs one chosen reading per digit string, and there are usually several: `doscientos`/`doscientas`, `ein`/`eins`, `septante`/`soixante-dix`, German years as `neunzehnhundert…`, Korean Sino or native, phone numbers grouped in any way. Picking one marks the others wrong. Generating all of them and taking the minimum is possible but expensive, hard to audit, and tends to forgive errors. It also multiplies token counts and so changes WER denominators. Words-to-digits is many-to-one and deterministic, matches what v4 already does for English, and keeps current reference token counts. Pick words-to-digits.

`runtime/web/src/verbalize/` already does the opposite direction. It should not be imported by the scorer, but it makes a good test generator (section 5).

### Both sides

Apply the same function to reference and hypothesis.

Hypothesis-only folding breaks the references that are written in words. A correct qwen transcript of `ko-longform-001` would be turned into digits and then compared with `아홉 시`.

The worry was that folding the reference destroys information about what the synth was asked to say. It does not destroy much: digit references carry no reading, so the fold leaves them alone, and the raw reference and hypothesis stay in the row's `extra` for adjudication. A fold applied to both sides is also harmless when it misfires on an ordinary word, since both sides change the same way. It is risky only when it makes two different utterances equal, which is what the rules below guard against.

What is deliberately lost: grammatical gender (`doscientos unidades` equals `doscientas unidades`). WER here measures intelligibility, not grammar, and v1 never checked agreement.

### Where it sits

Run the fold on the engine's token list, not as a regex on raw text. The French `thousands_re` groups digits separated by a space, so a text pre-pass that rewrote `deux quatre cent trois` to `2 403` would hand the engine `2403`. That is a repair of a defect, the thing v4 rejected as G3.

Three changes to the token stream are needed:

1. Punctuation produces a break token. The current regex drops punctuation, which would let `A las nueve, diecisiete` or `veinte. Uno` look adjacent.
2. The fold consumes runs of number words and digit tokens between breaks.
3. The time, currency-swap and ordinal markers are applied after the fold, so that `dix-sept heures` and `17 h` meet.

### Composition rules

Each language gets a small grammar: units, teens, tens, hundreds, scale words. A value is built with scales in strictly descending order.

- A repeated or ascending scale ends the number. `dos mil cuatrocientos tres mil ciento dieciocho` must not become `2403118`. As in v4, the orphaned scale word stays visible as a literal word.
- Digits may combine with scale words (`2 millones 403 mil 118` to `2403118`), but two digit tokens never join without a scale word between them, except in a cued digit run.
- A number that does not parse completely is left as it was. `einundzweihundertsiebenundvierzig` (`174719Z-kitten-nano`) is not German and stays wrong.
- `un`, `una`, `uno`, `une`, `ein`, `eine` and their inflections never fold alone. They do fold inside a number (`un millón`, `vingt et un`, `cero uno`).

### Scope

| class | rule | example in, out | deferred |
| --- | --- | --- | --- |
| cardinals | up to 10^9, compounds | `mil doscientas cuarenta y siete` → `1247` | billions and above |
| decimals | `coma`, `virgule`, `Komma`, `점`; `punto`, `point`, `Punkt` between two numbers. Right side is a cardinal or a digit sequence, trailing zeros stripped as `_canon` does | `trente-huit virgule cinq` → `38.5`; `Komma neunneun` → `.99` | |
| ordinals | 1 to 31, emit the existing `n°` token | `segundo` → `2°`, `fünfundzwanzigsten` → `25°`, `deuxième` → `2°` | ordinals above 31 |
| currency | `N euros con M céntimos`, `N euros M`, `N Euro M` with M from 10 to 99 or followed by the cents word | `1099 euros con 99 céntimos` → `1099.99 euros` | other currencies' subunits beyond those in the suites |
| times | `N Uhr M` → `N M Uhr`; `N heures M` → `N h M`; `las N y M` → `las N M` | `neun Uhr fünfundvierzig` → `9 45 uhr` | `y media`, `moins le quart`, `halb zehn`, `반` |
| dates | no date logic: cardinals and ordinals cover day and year, month names stay words | `drei März zweitausendsiebenundzwanzig` → `3 märz 2027` | numeric date formats |
| phones | after a cue (`más`, `plus`, `extensión`, `poste`, `Durchwahl`, `내선`), join adjacent numbers until a non-number | `treinta y cuatro novecientos quince` → `34915` | uncued digit runs in es/fr/de |

The `segundo` rule has one exception: after `un` or a number it is the time unit and stays a word.

Percentages, fractions, negative numbers and Roman numerals do not appear in the hardtext suites and are out of scope.

## 3. Versioning and migration

### Precedent

v4 (commit `0b477af`) added a standalone `en_normalize_v4.py`, registered `_normalize_v4`, extended `KNOWN_NORMALIZATION_VERSIONS`, moved the default and the M0 gate pin in one commit, and shipped `docs/normalization-v4-migration.md`. The es/fr/de/ko modules then joined the v4 epoch, and `docs/normalization-multilingual-v1.md` states that a later change to one of them becomes `_v2` and a new epoch.

### v5

- New files `ml_normalize_common_v2.py` (copy of the engine plus break tokens), `ml_spoken_numbers_v1.py` (shared parser and per-language tables), and `es_/fr_/de_/ko_normalize_v2.py`. The v1 files are not edited. The Korean flag was added to the shared engine in place; this time the change is large enough that a copy is safer.
- `_normalize_v5` dispatches es/fr/de/ko to the v2 modules and everything else to `_normalize_v4`. English output is identical by construction.
- `docs/normalization-v5-migration.md` records the rules, per-cell effects and errata.

### Comparability

v4 and v5 values must not be compared for es/fr/de/ko. English values are numerically equal, but rows still have to be re-scored under v5, because the gate selects rows by the pinned version label.

### Backfill

A backfill is needed, and `ttseval rescore` alone cannot do it. It reads only `manifest.jsonl` transcriptions:

| source of the stored hypotheses | runs | reachable by |
| --- | --- | --- |
| manifest | whisper lane of most runs; both lanes of `213609Z-piper` | `rescore` |
| `transcripts-qwen3-asr-0.6b.jsonl` in the run dir | the piper, kitten, pocket and melo dual-ASR runs | `ingest-asr` again |
| run-dir whisper transcripts and `ops/kaggle/asr-lane-qwen3tts/out/`; manifest has no transcriptions | `192954Z-qwen3-tts-0.6b`, `203709Z-qwen3-tts-1.7b` | `ingest-asr` again |

`rescore` on `192954Z` would append no rows and report success.

Every utterance row already stores `reference` and `hypothesis`, so add `ttseval rescore --from-db --normalization-version v5`: for each (run_id, utterance_id, metric), take the newest row and append a v5 row with `rescored_from_version`. It stays inside the harness (hard rule 1) and needs no audio or transcript files.

It must process runs in their original time order. The gate deduplicates by (model, lang, metric, utterance_id) and keeps the newest timestamp, ignoring run_id. `piper` has two es runs (`173200Z`, and `213609Z` with the newer voice), and melo has four ko runs. Re-scoring an older run last would make it the current evidence.

### Order of landing

1. v5 selectable, default still v4.
2. Backfill with an explicit `--normalization-version v5`.
3. Flip the default and the `m0.json` pin together, and update the two tests that assert v4 as default and the version tuple.

This differs from v4 on purpose: flipping first leaves the gate with no rows at the pinned version until the backfill finishes.

v5 does not change any threshold or make es/fr/de/ko blocking. That is a separate decision once v5 numbers exist.

## 4. Failure modes

### Spanish

| trap | real or representative case | handling |
| --- | --- | --- |
| `y` inside compounds and between hour and minute | `treinta y ocho`; verbalizer writes `nueve y cuarenta y cinco` | `y` composes only tens (30 to 90) plus unit; the time rule handles `las N y M` |
| two numbers side by side | `A las nueve, diecisiete testigos` (longform) | break token; grammar also rejects unit plus teen |
| article or number | `cada una`, `una década` | never fold alone |
| fused and apocopated forms, gender | `veintiún`, `veintiuna`, `doscientas`, `cien`/`ciento` | lexicon entries |
| near miss that must stay an error | `dos mil veintiuna` for 2027 (`192954Z-qwen3-tts-0.6b`, dates-001) | folds to `2021`, still wrong |
| wrong word in a phone | `plus Twenty cuatro`, `al plus veinticuatro` for `+34` (same run, phones-001) | stays wrong; English words are not folded |
| ordinal suffix read aloud | `uno punto el lugar` for `1.er` (`173200Z-piper`) | stays wrong |

### French

| trap | case | handling |
| --- | --- | --- |
| additive and multiplicative tens | `soixante-dix`, `soixante et onze`, `quatre-vingts`, `quatre-vingt-dix-neuf` | `quatre vingt` is one unit of 80; `soixante` and `quatre-vingt` take 10 to 19 |
| Belgian and Swiss forms | `septante`, `octante`, `nonante` | lexicon entries |
| `et` | `vingt et un` against `2e, et ils` | composes only before `un` and `onze` after a ten |
| digit-grouping repair | `deux quatre cent trois` | token-stage fold, never re-joined by `thousands_re` |
| dropped or changed digits | `deux mille vingt et cinq` (2025 for 2027) | stays wrong |
| hallucinated scale | `en millions de yuans` (`192954Z-qwen3-tts-0.6b`, currency-001) | a bare `millions` with no multiplier stays literal |

### German

| trap | case | handling |
| --- | --- | --- |
| one-word numbers | `zweimillionen…`, `vierhundertdreitausendeinhundertachtzehn` | split the whole token into number morphemes; any leftover means no fold |
| number stems inside nouns | `Jahrzehnt`, `dreifach` | same whole-token requirement |
| reversed units and tens, split by the ASR | `neun und vierzig` (`173319Z-piper`) | join only unit + `und` + tens of 20 or more, so `drei und vier` is untouched |
| irregular and folded spellings | `sechzehn`, `siebzig`, `dreißig` becomes `dreissig` | lexicon written after eszett folding |
| year reading | `neunzehnhundertneunundneunzig` | a multiplier of 11 to 99 before `hundert` is allowed |
| separator read aloud | `ein Punkt zweihundertsiebenundvierzig` for `1.247` (`192954Z-qwen3-tts-0.6b`) | folds to the decimal `1.247`, the reference canonicalises to `1247`, still wrong |
| dropped group | `neunundneunzig Komma neunneun` for `1.099,99` (`174719Z-kitten-nano`) | folds to `99.99`, still wrong |

### Korean

Korean number syllables are also ordinary syllables: 이 (two, or "this"), 일 (one, day, work), 사 (four, as in 회사), 오 (five, as in 오전), 만 (ten thousand, or "only"), 구, 천, 공. `청구` misheard as `천구` (several melo and qwen3-tts rows) would read as 1009. So Korean folds only when anchored:

- A span folds only if it starts at a word boundary and a known counter follows (particles may trail the counter: `명에서`, `번으로`). The counter lists in `verbalize/ko.ts` are the starting point.
- Native numerals go with 시, 명, 개, 살 and the other native counters (`아홉 시`, `열일곱 명`); Sino-Korean goes with 년, 월, 일, 분, 원, 층, 등, 번 and the rest (`이십오 일`). Sino is also accepted before native counters from 20 up (`천이백사십칠 개`).
- A wrong numeral system at small values (`구 시` for 9시) is a real reading error and stays unfolded.
- Irregular months 유월 and 시월 are lexicon entries.
- `삼십팔 점 오` and `삼십팔점오` both give `38.5`.
- Digit-by-digit phone readings (`공이 오오오 공일삼이`) fold only when consecutive all-digit-syllable words total at least 7, or after `내선`.

Mixed forms compose like other languages: `200만` is `2000000`. The melo defects stay: `1, 200만 흔 일곱` for 1,247 and `이 사영삼 백십팔` for 2,403,118 (`185516Z-melotts`). qwen's `천구백구십 원` for `1,099,990원` folds to `1990`, which is still wrong.

Homographs that do fold on both sides, such as `이 일` meaning "this task", change both strings identically.

### All languages

The fold does not fix whisper writing reference-shaped digits for defective audio, or an ASR answering in the wrong language (`one hundred ninety nine` inside a Spanish hypothesis, qwen 1.7b). Worse-of-two helps with the first; the second stays an error.

## 5. Plan and effort

Each slice is one commit with its tests, and none changes default behavior until the last.

| slice | content | done when |
| --- | --- | --- |
| 1 | engine v2 with break tokens, fold disabled; `_normalize_v5` registered | v5 equals v4 on every stored non-en reference and hypothesis |
| 2 | Spanish cardinals and decimals | round-trip `parse(verbalize(n)) == n` for 0 to 10,000 plus sampled values up to 10^9; the never-repair cases pinned |
| 3 | German cardinals, decompounder | same |
| 4 | French cardinals | same, including 70 to 99 exhaustively |
| 5 | ordinals, currency, time rules for es/fr/de | hardtext digit references and their verbalized forms normalize identically |
| 6 | cued phone runs | real phone rows above; `2 403 118` stays unjoined |
| 7 | Korean anchored fold | homograph negatives (`청구`, `회사`, `오전`, `이 software`) plus the round-trip |
| 8 | `rescore --from-db`, preserving run order | dedup test with two runs of one model |
| 9 | backfill, per-cell v4 to v5 table, migration note, default and pin flip | every changed row has been read; gate passes |

The round-trip fixtures come from the TypeScript verbalizer, dumped to a committed JSON file so pytest needs no Node. The verbalizer is being edited as of this writing, so generate fixtures from a committed revision. The round-trip only proves the parser accepts canonical forms. The never-repair pins and the slice 9 row review are what catch over-folding, and they should be written from the database rows and reviewed by someone other than the author of the parser.

Effort: roughly 800 to 1,100 lines of parser and tables and a similar amount of tests. As agent work this is about 3 to 4 hours of wall clock for slices 1 to 9, mostly test iteration, plus the human or second-agent review of the changed rows. German decompounding and Korean anchoring carry the most risk; es, fr and de can ship as v5 without Korean if slice 7 slips, but then Korean would need its own later epoch.

## Open questions

- Should a wrong grammatical gender count as an error? This design says no.
- Should whisper-only digit agreement be flagged in the gate report for digit-bearing utterances? v5 makes the lanes comparable, which makes this visible but does not decide it.
- URL, email and code-mix references still need reading forms. That is a separate item from the multilingual dual ASR note and v5 does not touch it.
