# Number verbalization in the browser runtime (es, fr, de, ko, en)

Date: 2026-12-22. Code: `runtime/web/src/verbalize/`. Tests: `runtime/web/test/verbalize.test.mjs`.

The pocket multilingual lanes showed that digits reaching the acoustic model turn into noise (`2026-12-22-pocket-multilingual-number-void.md`). `verbalize(text, lang)` rewrites digit strings and number formats into words before G2P and leaves the rest of the text alone. It has no dependencies. It is a separate artifact from the scoring normalizers in `eval/ttseval`, which go the other way, and nothing under `eval/` changed. It is not wired into the worker yet; the English G2P path still uses `g2p/normalize.mjs`.

## Policy per language

| | es | fr | de | ko | en |
|---|---|---|---|---|---|
| Thousands | dot, narrow space | space, narrow space, dot | dot, narrow space | comma | comma |
| Spelling | RAE, "y" only between tens and units | traditional hyphens and "et un" | one word below a million, leading "hundert"/"tausend" without "ein" | spaced by 만 units, "만" not "일만" | reuses `g2p/numwords.mjs` ("and", commas) |
| Decimals | coma (punto if written with a dot); up to three fraction digits read as a number | virgule, same rule | Komma, digit by digit | 점, digit by digit | point, digit by digit |
| Clock | nueve y cuarenta y cinco | neuf heures quarante-cinq | neun Uhr fünfundvierzig | 아홉 시 사십오 분 | nine forty-five |
| Dates | d de mes de año | premier for day 1 | inflected ordinal, "am dritten März" | 년 월 일, 유월 and 시월 | month, ordinal, year |
| Money with cents | con N céntimos/centavos | bare number after the unit | bare number after the unit | 점 decimal | and N cents |
| Phones | digit by digit, comma between groups | same | same | same, 0 is 공 | same |

The training transcripts (MLS, Zeroth) are already verbalized, and the runtime has to match them. I looked at a few MLS Spanish lines only, to confirm that numbers appear as words. The spellings above follow standard orthography and have not been counted against the corpora, so German joining, the leading "ein", Korean spacing and the currency readings are the first things to check once the shards are on hand.

### Korean native and Sino numerals

Sino-Korean is the default: dates, minutes, money, ranks (등), labels (번, 호, 층), ages with 세, and any number of 100 or more. Native numerals are used for clock hours 1 to 12, for counts under 100 before 개, 명, 살, 마리, 잔, 병, 권, 장, 곳, 군데, 가지, 벌, 채, 그루, 송이, 켤레, 달 and 배, for 시간 under 24, and for 번째 (첫, 두, 세). Hours 13 to 23 are Sino.

## Suite coverage

Every utterance in the five suites goes through the tests: output has no digits, and utterances without digits come back unchanged. The strings in the "pinned" column are compared exactly.

| Utterance with digits | es | fr | de | ko | en | pinned |
|---|---|---|---|---|---|---|
| numbers-001 (grouped, decimal) | ok | ok | ok | ok | ok | es, fr, de, ko |
| numbers-002 (millions, pi in en) | ok | ok | ok | ok | ok | es, fr, de, ko |
| numbers-003 | | | | | ok | |
| dates-001 | ok | ok | ok | ok | ok | all |
| dates-002 | | | | ok | ok | ko, en |
| currency-001 | ok | ok | ok | ok | ok | all |
| ordinals-001 | ok | ok | no digits | ok | ok | es, fr, ko |
| urls-001 (year inside a URL) | ok | ok | ok | ok | ok | es |
| phones-001 | ok | ok | ok | ok | ok | all |
| abbrev-001 (hour) | ok | ok | ok | ok | ok | es, fr, de, ko |

"ok" means the tests found no digit left and the output was read over once. It does not mean a native speaker or an ASR lane has checked it.

Other checks: cardinals for 0 to 1100 plus 4,000 sampled values up to 2^31 are read back by small parsers in the test file and must give the same number; 3,000 random number-shaped strings per language leave no digit; the type-stripped build gives the same output as the source. As a one-off outside the tests, the same 5,101 values were compared with Python `num2words`: fr, ko and en matched exactly, es differed only where `num2words` writes "uno mil", and de differed only in the optional "ein" before hundert and tausend.

## Byte budget

`pnpm build:verbalize` strips types with Node's built-in `stripTypeScriptTypes` into `runtime/web/dist/` (ignored by git). Brotli quality 11, unminified, all five languages plus the English number words:

| | raw | brotli |
|---|---|---|
| files compressed one by one | 36,542 B | 14,068 B |
| one bundle | | 10,595 B |

The target was under 150 KB for four languages.

## Known gaps

Agreement is guessed from the next word. es picks feminine from noun endings (-a, -as, -ión, -dad) with a short exception list, so "doscientas fotos" comes out right and "doscientas manos" or "doscientos flores" do not. fr only makes "une" before a few nouns and -tion words. de chooses the ordinal ending from the preceding article, so case without an article falls back to "-te" (a numeric date "03.03.2027" with nothing before it reads "dritte März"), and "ein/eine" depends on a short feminine list.

German years from 1100 to 1999 are read in hundreds only after a month, "Jahr", "seit", "im" and similar; elsewhere they are cardinals. A German number followed by a period counts as an ordinal only before a month, a few nouns, or after an article.

Korean 번 is always Sino, so "3번 봤어요" (three times) reads 삼 번 instead of 세 번. Counters not in the list get Sino numerals.

Not handled: fractions ("1/2"), ranges (the hyphen stays, "diez-veinte"), roman numerals, units such as km or kg, scale suffixes outside English dollars ("5 Mio"). Abbreviations and URL/e-mail spoken forms now are handled — see `2026-12-22-verbalize-url-email-abbrev.md`: abbreviations keep their written form (masked during number passes), URLs and e-mail addresses are respelled with per-language letter names. Numbers over 15 digits are read digit by digit. Phone numbers are read digit by digit even where a language normally groups them in pairs.
