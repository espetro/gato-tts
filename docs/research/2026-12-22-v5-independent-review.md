# Independent review: normalization v5 rows

Date: 2026-12-22. Reviewer: an agent other than the parser author, per the open
check in `docs/normalization-v5-migration.md`. Scope: the backfilled v5 rows in
`eval/db/results.jsonl` (5013 lines), the fold implementation
(`eval/ttseval/ml_normalize_common_v2.py`, `ml_spoken_numbers_v1.py`,
`*_normalize_v2.py`), and `eval/ttseval/score.py` at commit `80b7b31`. Nothing in
`eval/` was modified. Full suite: 349 passed.

## 1. Worst-first audit: the two worsening ko cells (qwen3-tts-1.7b)

Both come from the whisper lane of run `20261222T203709Z-qwen3-tts-1.7b-1cf8869a`.
Verdict for both: **(a) correct fold exposing real errors**. The reference is
byte-identical at v4 and v5 in both rows; only wrong hypothesis tokens lengthen.

### ko-numbers-002, 0.273 -> 0.333

- Reference: `인구는 10년 동안 2,403,118명에서 2,511,006명으로 늘었습니다.` — unchanged by v5.
- Hypothesis: `인구는 10년 동안 2,403,118명에서 2천 와빙천 만출 1권 1권 명으로 늘었습니다.`
- v5 change: `2천` -> `2000`. Everything else (`와빙천`, `만출`, `1권 1권` for `2,511,006`)
  is garbled speech that no normalization can map to `2511006`. The CER rise comes from
  `2000` (4 chars) vs `2천` (2 chars) on a hypothesis that is wrong either way. Correct
  punishment, not a fold artifact.

### ko-phones-001, 0.467 -> 0.667

- Reference: `근무 시간에 02-555-0132 또는 내선 4407번으로 전화하세요.` — unchanged by v5.
- Hypothesis: `근무시간의 궁이 5555영세프아이 5억 억 132 또는 내선 4400설번으로 전화하세요.`
- v5 change: `5억` -> `500000000`. The hypothesis is garbage (`궁이`, `영세프아이`,
  duplicated `억`, `4400설번`); expanding `5억` makes the wrong string longer, which CER
  counts. Correct.

### What improved nearby

ko-longform-001, 0.049 -> 0.015: the reference words `아홉 시`, `열일곱 명`,
`사십 년` fold to `9 시`, `17 명`, `40 년`, matching whisper's digit forms. The
remaining 0.015 is a real mishearing (`창관인` for `참관인`). This is the fold doing
exactly what the design intends.

As the migration note says, these cells do not decide the ko leader change anyway
(0.6b wins at v5 even against 1.7b's v4 value).

## 2. Sample audit of the big improvements (es numbers / phones / dates)

Eight changing rows with |Δ| > 0.3 inspected, reference and hypothesis normalized
through the actual v5 code. All folds map spoken forms to the right digit strings;
every residual error is a real one:

- `174554Z`-style es-numbers-002 (piper, qwen 0.6b lane): 1.300 -> 0.000 —
  `dos millones cuatrocientos tres mil ciento dieciocho` -> `2403118` both sides, exact.
- es-numbers-001 (piper, 0.6b): 1.500 -> 0.500 — numbers fold to `1247` / `38.5`
  correctly; residual `el dota de` / `lo dele` is real garbling.
- es-phones-001 (piper, 0.6b): 1.308 -> 0.000 — cued run folds to `más 34915550132`
  and `extensión 4407`, exact on both sides.
- es-phones-001 (qwen3-tts-0.6b, 0.6b lane): 1.385 -> 1.077 — the fold deliberately
  does not rescue `plus twenty 4 97 55 0 1 30 2`: English words stay unfolded, the
  `400 cuatrociento` hallucination stays an error. Exactly the design's trap case.
- es-dates-001 (qwen3-tts-0.6b, 0.6b lane): 0.500 -> 0.062 — the near miss
  `dos mil veintiuna` folds to `2021`, still wrong against `2027`. The fold repairs
  format, not content.
- es-dates-001 (qwen3-tts-0.6b, 1.7b lane): 0.500 -> 0.000 — perfect fold, both sides.

## 3. Adversarial tests through the fold implementation

Run directly against `ttseval.score.normalize(..., 'v5')`. All design traps pass:

- es: `treinta y ocho`->`38`; `veintiún días`->`21 días`; `mil noventa y nueve coma
  noventa y nueve euros`->`1099.99 euros`; `las nueve y diecisiete testigos` and
  `las 9 y 17 testigos` both -> `las 9 17 testigos`; `más treinta y cuatro novecientos
  quince`->`más 34915`; `uno punto el lugar`, `cada una década`, `en millions de
  yuans` stay literal; written `2 403 118` never joins.
- Repeated-scale guard: `dos mil cuatrocientos tres mil ciento dieciocho` ->
  `2403 mil 118` — it does not become `2403118`; the orphaned `mil` stays visible
  per the composition rule. The beyond-design million-remainder rule composes
  `2 millones 403 mil 118` -> `2403118` only when no scale is repeated.
- fr: `soixante-dix`->`70`, `soixante et onze`->`71`, `quatre-vingt-dix-neuf`->`99`,
  `quatre-vingts`->`80`, `septante`->`70`, `vingt et un`->`21`,
  `mille deux cent quarante-sept`->`1247`.
- Digit-grouping repair: `deux quatre cent trois` -> `2 403`, never re-joined into
  `2403` — the token-stage fold keeps the boundary visible.
- de: `eintausendzweihundertsiebenundvierzig`->`1247`; the non-German
  `einundzweihundertsiebenundvierzig` stays literal; `neun und vierzig`->`49`;
  `neunzehnhundertneunundneunzig`->`1999`; `drei und vier` -> `3 und 4` (units fold
  separately but do not join — no repair; note the design doc says "untouched", the
  pinned test `test_normalize_v5.py:105` says `3 und 4`; a wording mismatch, not a
  scoring hazard since both sides fold identically and `34` is still distinct).
- ko: anchored fold `천구백구십구 년 십이 월 이십오 일`->`1999 년 12 월 25 일`;
  `아홉 시 열일곱 명 사십 년`->`9 시 17 명 40 년`; digit-run phone `공이 오오오
  공일삼이`->`025550132` (7+ all-digit syllables); `내선 사사공공번으로`->`내선 4400
  번으로`; homographs `청구`, `회사`-style words and the wrong-system `구 시` stay
  unfolded; `5억`->`500000000` (the documented lengthening).

## 4. Fold symmetry and double-folding

`error_rate` (score.py:115) normalizes reference and hypothesis each exactly once
with the same version function. `_normalize_v5` dispatches to the v2 module, where
the fold runs once per run-of-tokens between break tokens inside the engine; the
engine output is joined text and is never re-fed through a normalizer. The v1 files
are untouched and v4 is unchanged. There is no double-folding and no
hypothesis-only path. Reference corruption risk is bounded by construction: digit
references pass through unchanged, and word references fold identically on both
sides. The one information loss the design accepts — grammatical gender in Spanish
hundreds — is a deliberate WER/intelligibility trade-off, recorded in the design.

## 5. Verdict

- **es: flip-safe.** Biggest movers audited row-by-row; near-misses and code-mixed
  hypotheses keep scoring as errors; inverted compounds (`treinta y ocho`,
  `diecisiete`, `veintiún`) and the repeated-scale guard behave per design.
- **fr: flip-safe.** Additive tens (70/80/90 families) and the `deux quatre cent
  trois` grouping trap both verified; no over-folding found.
- **de: flip-safe**, with a doc nit: the design says `drei und vier` stays
  "untouched" while the implementation and its pinned test fold it to `3 und 4`.
  Harmless for scoring (symmetric, no join, `34` still distinct) but the design
  doc should be corrected to match the pinned behavior.
- **ko: flip-with-caveats.** The fold itself is correctly anchored and the worsening
  1.7b cells are genuine errors being punished more, not artifacts. The caveat is a
  known CER mechanic, already documented in the migration note: when a garbled
  hypothesis contains an anchored numeral, folding lengthens the wrong string and
  inflates CER beyond what the speech error alone would cost at v4. This is
  defensible (the row is wrong either way) but it means ko v5 values are not strictly
  "same errors, fairer count" — a handful of very bad transcripts move for format
  reasons. It does not affect the leader change and no ko row audited flipped from
  pass to fail spuriously.

**Recommendation: flip the default and the M0 pin.** The v5 rows are trustworthy for
es, fr and de, and trustworthy-with-the-documented-lengthening-caveat for ko. The two
worsening ko cells are correct classifications of bad speech. Suggested before or
with the flip commit: fix the `drei und vier` wording in the design doc to match the
pinned `3 und 4` behavior, and re-run the backfill after any new v4 runs land, per
the migration note.
