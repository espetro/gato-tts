# Verbalize: URLs, e-mails and abbreviations for es/fr/de/ko/en

Date: 2026-12-22. Library work in `runtime/web/src/verbalize/` only — nothing is wired into
the worker runtime. Follows the verbalized-teacher probe
(`2026-12-22-verbalized-teacher-probe.md`), which left urls/emails/abbreviations as the
residual frontend void.

## Byte budget

Measured with `node scripts/build-verbalize.mjs` (brotli quality 11).

| | raw | brotli (per file) | brotli (one bundle) |
|---|---|---|---|
| before | 36,542 | 14,068 | 10,595 |
| after | 44,126 | 17,097 | 12,623 |
| budget | — | — | 150,000 |

+2.0 KB brotli for the URL/e-mail spelling engine, five letter-name tables, TLD tables and
abbreviation guards. The earlier "~14 KB" figure is the per-file number; either way the headroom
is >10x.

## Coverage against the hardtext suites

Every urls/emails/abbreviations entry in `eval/ttseval/suites/hardtext-{es,fr,de,ko,en}.jsonl`
is now pinned exactly in `runtime/web/test/verbalize.test.mjs` (29/29 tests green, all previous
number/date/currency pins unchanged).

| lang | urls | emails | abbreviations |
|---|---|---|---|
| es | es-urls-001: full spelling ("e jota e eme pe ele o punto com barra … guion dos mil veintiséis punto pe de efe") | es-emails-001: local part + domain fully spelled, "arroba", "punto" | Dr., Av., p. m. kept verbatim (pin) |
| fr | fr-urls-001: full spelling ("… point com slash … tiret deux mille vingt-six point pé dé èf") | fr-emails-001: fully spelled, "arobase", "point" | Dr, Pr, av. kept verbatim (pin) |
| de | de-urls-001: full spelling ("be e i es pe i e el Punkt de e Schrägstrich …") | de-emails-001: fully spelled, "at", "Punkt" | Dr., Prof., Hauptstr., ca. kept verbatim (pin) |
| en | en-urls-001: full spelling ("e x a m p l e dot com slash … dash two thousand and twenty-six dot p d f") | en-emails-001: fully spelled, "at", "dot" | Dr., Prof., St., Ave., p.m. kept verbatim (new pin); FBI/CIA/NASA/NSA untouched (no digits, byte-for-byte rule) |
| ko | ko-urls-001: full spelling with Korean letter names ("이 엑스 에이 엠 피 엘 이 점 컴 슬래시 …") | ko-emails-001: fully spelled, "골뱅이", "점", TLDs "컴"/"오알"/"케이알" | KTX kept verbatim (pin); 박사 already native text |

## Conventions

**URLs and e-mails** (`net.ts`, table-driven per language):

- The scheme (`https://`, `http://`) is dropped; hosts and paths are spoken. `www.` is spelled
  like any other label ("uve doble …" / "double vé …" / "we …" / "더블유 …").
- Every Latin-letter run is spelled with the language's own spelling-aloud letter names
  (es "jota"/"eñe", fr "bé"/"zède", de "zett"/"ypsilon", ko 에이/씨/제트 in the Koreanized IT
  convention, en a–z). This follows each language's natural convention; no qwen3 teacher
  evidence was pulled for letter-spelled input (deemed not cheap — flagged as follow-up).
- Digits inside URLs/emails read as whole numbers ("2026" → "dos mil veintiséis" /
  "zweitausendsechsundzwanzig" / "이천이십육"), continuing the pre-existing convention.
- Connective vocabulary: es arroba/punto/barra/guion/guión bajo; fr arobase/point/slash/tiret/
  tiret du bas; de at/Punkt/Schrägstrich/Bindestrich/Unterstrich; en at/dot/slash/dash/underscore;
  ko 골뱅이/점/슬래시/대시/언더스코어. "+" in e-mail locals uses the existing number plus-word.
- TLDs spoken as words: com/org/net/edu/gov/info in all five languages (ko: 컴/오알지/넷/이디유/
  지오브이/인포); country codes not in the table (de, es, fr) are spelled letter by letter
  ("Punkt de e").
- Case is ignored (suites use lowercase); non-ASCII letters in domains pass through unchanged.

**Abbreviations** stay in their written form. The suite references — and the pinned test
expectations derived from them — keep "Dr.", "Av.", "p. m.", "ca.", "KTX" etc. verbatim, and
the harness rule "digit-free text is returned byte for byte" forbids touching en-abbrev-002
("FBI, CIA and NASA …", no digits). Expansion was therefore not attempted; instead each language
carries a small table (suite abbreviations plus same-family neighbors: es Dra./Avda./Sres.,
fr Mme/Mlle/etc., de bzw./z. B./d. h./Str., en Mr./Mrs./e.g./i.e., ko KBS/SBS/CEO…) that masks
them with private-use placeholders while the number passes run, so their full stops can never
be misread as sentence ends or ordinal marks, then restores them byte for byte.

**Test changes**: one existing assertion was adjusted, not weakened — the suite-wide invariant
now strips URL/e-mail spans before checking that digit-free words survive in order and before
the byte-for-byte check (spelled URLs legitimately remove "https"/"ejemplo" from the surface).
The `es-urls-001` pin changed from digit-only verbalization to the full spoken form; that is
the coverage extension itself. All number/date/currency/phone pins and the round-trip parsers
are untouched.

**ko caveat**: ko URLs/emails in the wild are mostly Latin text, and the ko suite has exactly
one URL and one e-mail entry; both are covered and pinned above. Zeroth-transcript corpora are
pre-verbalized, so Korean-language exposure of these forms depends on shard-time verbalization
rather than runtime input; runtime ko coverage for Latin URLs is the same engine as the rest.

## Honest gaps

- No qwen3 teacher check for letter-spelled input; conventions follow native spelling-aloud norms.
- Abbreviation tables are deliberately not a general engine — only suite + same-family entries.
- Uppercase-only conventions (e.g. all-caps hostnames) are spelled identically to lowercase.
- No punycode/idna handling.
