# Verbalizer integration design: where number verbalization lives

Date: 2026-12-23. Design only — nothing implemented. Reads:
`~/Documents/tiny-tts-adversarial-report.md`, `~/Documents/tiny-tts-stack.md`,
`~/Documents/tiny-tts-iteration-plan.md`, `docs/decisions.md` (2026-12-22
verbalized-teacher-probe and codec-architecture entries),
`docs/research/2026-12-22-verbalized-teacher-probe.md`,
`runtime/web/src/verbalize/` (the library itself), `eval/ttseval/synth/base.py`
(the adapter spec), `docs/normalization-v5-migration.md`. One correction to
the task premise up front: **the verbalizer is not Python** — it is a
TypeScript library at `runtime/web/src/verbalize/` (`core.ts` scanner +
per-language tables `en/es/fr/de/ko.ts` + `net.ts` urls/emails,
`verbalize(text, lang)` exported from `index.ts`), with abbreviation masking
(`core.ts:52,122`); this materially changes the WASM analysis below.

## 1. Inference-time vs training-time vs both

**What the companion documents already decided.** The stack doc's tokenizer
plan and M5 assume a shared multilingual tokenizer over *raw* transcripts,
and the adversarial report §2.2 argues end-to-end models "trained on enough
raw text internalize most" of the frontend, "and what remains is
deterministic rewrite rules that compress well" — that is the verbalizer.
More bindingly, `docs/decisions.md` (2026-12-22, verbalized-teacher probe)
already ruled: "training data never teaches number reading (zero digit
strings in 960 MLS shard transcripts, corpus-inherent), so inference-time
verbalization is THE number path". The probe evidence: feeding verbalize.js
output to qwen3-tts dropped mean WER on the 12 worst alphanumeric utterances
0.564 → 0.316 with near-zero on numbers/ordinals/currency, and the ko arm
was neutral (ko has one spoken digit form; no frontend void). This doc
follows that decision and designs the integration; it does not reopen it.

**Why training-time exposure cannot substitute.** The void is corpus-inherent:
MLS/zeroth transcripts contain essentially no digit strings (measured: zero
in 960 shard transcripts, decisions.md), so "train on verbalized data" is not
available as a primary strategy — there is nothing to augment from at scale
beyond synthetic insertion, which teaches exactly the reader you insert and
re-introduces the one-reading-per-digit-string problem the v5 design rejected
(digits-to-words needs a chosen reading, `docs/research/2026-12-22-spoken-number-normalization-design.md` §2).
Augmentation is a legitimate *complement* for the residual cases the
verbalizer defers (companion docs are silent on which; the v5 migration note
lists `y media`, `moins le quart`, ordinals > 31 as unhandled), but it cannot
be the number path.

**Verdict: inference-time verbalization as the universal frontend, applied
uniformly to every model we ship; training-time exposure only as a later
complement for deferred surface forms.** Both is the steady state; the
verbalizer is what makes the model shippable at all.

**Eval honesty.** The concern: if our model receives pre-verbalized input,
are we hiding incompetence? No, under v5 — and the decision doc already
carried this caveat: "whisper re-emits digits so scoring against original
references is the honest metric". The eval suite's references stay in
user-typed (digit) form; the harness verbalizes only the *input to our
synth*; the ASR hypothesis comes back in spoken or digit form and v5
normalization folds both sides to digits (`error_rate` normalizes reference
and hypothesis identically, `eval/ttseval/score.py:115-123`). What is scored
is therefore: user text → (our frontend → our model) → audio → ASR, against
user text → reference reading. The model still has to *say the number
correctly* — the verbalizer only chooses the reading, exactly as a shipping
frontend would. The incompetence a verbalizer could hide (wrong reading
conventions, e.g. Spanish inverted compounding) is pinned instead by the
adversarial v5 fold tests and the never-repair pins
(`eval/tests/test_normalize_v5.py`), which hold the fold to mapping spoken
forms to the right digit strings. Kitten and Piper, by contrast, ship their
own internal frontends and receive raw text — that is their product
behavior and it is what the baseline matrix already measured
(es numbers: kitten-nano 0.367, our incumbent rows at v5).

## 2. WASM runtime constraint

Premise correction first: no port is needed for the shipping path — the
verbalizer already IS the runtime's language. `runtime/web/src/verbalize/`
is TypeScript consumed by the M1 WASM worker runtime (pnpm/onnxruntime-web
lane, M1 slice landed 2026-12-22 per AGENTS.md), so integration is an import
in the worker, bundled and brotli'd with the rest of the runtime (~12.6 KB
class for the verbalizer alone by the task's own measurement — negligible
against the M1 gate's 6.4 MB brotli runtime+model+voice measurement,
`docs/decisions.md` M1 byte-budget entry). The stack doc's alternative
(shipping a rewrite layer in the runtime binary, the Phonon pattern,
`tiny-tts-stack.md` "Data stack" / adversarial report §2.2) is exactly this
code.

The real constraint is the **eval harness side** (Python): the harness must
produce the same verbalized input the runtime would. Options, honest
assessment:

- **Node subprocess from the harness** (precedent: the verbalized-teacher
  probe drove verbalize.js exactly this way, `ops/probes/verbalized-teacher-2026-12-22/synth.py`).
  Zero porting risk — the scored input is byte-identical to what ships — at
  the cost of a node dependency in eval environments. For a machine that
  already runs faster-whisper and Qwen3-ASR, one more binary is noise.
- **Compile the TS to WASM and run it from Python** (node-free): technically
  clean (the code is dependency-light pure TS) but adds a wasm-bindgen/
  component-model toolchain and a Python host for ~200 lines of scanner —
  engineering effort with zero behavioral gain over the subprocess.
- **Reimplement in Python**: rejected on principle — two sources of truth
  for a deterministic contract; drift between the scored frontend and the
  shipped frontend is exactly the train/inference parity bug class the
  Hindi-pruning paper warns about (adversarial report §1) and that M1's gate
  exists to catch.
- **Server-side pre-verbalization**: viable only for non-interactive batch;
  the product is a streaming runtime, so this defers rather than solves.
  Useful temporarily for the CPU experiments below.

## 3. Honest comparison methodology in ttseval

The adapter registry is spec-driven (`load_synthesizer`, `eval/ttseval/synth/base.py:36-68`,
spec format `kind:arg`, e.g. `pocket:spanish:weights=…` used by
`ops/evaluate_es_train.sh`). Design:

1. **A spec wrapper, not a per-adapter fork**: `verb:<inner-spec>` applies
   `verbalize(text, lang)` to every utterance's text before delegating to
   the inner synthesizer, with `lang` taken from the run's `--lang` (the
   suites are per-language and utterance ids carry the language). One
   wrapper covers pocket/phonon/our students; no adapter code changes.
2. **Incumbents stay raw.** kitten/piper/melo adapters run unverbalized —
   that is their shipped behavior. The verbalizer is *our* frontend; giving
   it to incumbents would measure a hybrid that no product is.
3. **References never change** (hard rule 5, suite integrity); v5 does the
   fold. Rows are tagged (spec string + normalization_version in `extra`)
   so raw-vs-verbalized comparisons are database queries, not re-scores.
4. **The published comparison is product-level**: user text in, audio out,
   v5-folded WER/CER, worse-of-two-ASR gating as today. A secondary,
   explicitly-labeled diagnostic row may score our model raw (no verbalizer)
   to quantify the frontend's contribution — the same shape as the
   verbalized-teacher probe's raw-vs-verb pairs — but it is a diagnostic,
   not a gate row, and must never be presented as our model's number
   competence.
5. **Nothing-grades-itself**: the wrapper calls the committed verbalizer via
   node; the harness scores audio. The parity risk (harness verbalization ≠
   runtime verbalization) is bounded by both calling the same committed TS
   module; a golden-file test pins a dozen suite utterances' verbalized
   forms across the node and (future) bundled-JS paths.

## 4. Sequencing

1. **Now (CPU, no GPU): the repaired-es-artifact verbalize delta.** The
   es readout artifact (post encoder repair) exists locally; score hardtext-es
   numbers/phones/dates raw vs `verb:`-wrapped through ttseval with v5, both
   ASR lanes. This is the cheapest decisive number: it measures the frontend
   void on our own student the way the probe measured it on the teacher.
   Cost: CPU ASR minutes + one harness wrapper; no training.
2. **Then: the `verb:` spec wrapper + golden-file test** (section 2/3), so
   every subsequent model row is scored product-honestly by default.
3. **Runtime wiring** (verbalize in the M1/M-series worker path): pure TS
   import; lands with the next runtime slice, gated by the same parity
   discipline as M1.
4. **GPU-dependent (after scale-up readouts):** only the training-time
   complement — synthesizing verbalized-form coverage for the deferred
   surface forms — touches training, and it is optional, per-language, and
   independent of the inference path.

**Deliberately not sequencing:** retraining for number competence (void is
corpus-inherent — the verbalizer is the answer), and any incumbent
verbalization (their frontends are their product).

**Open questions the companion docs do not settle** (recorded, not decided
here): should the `verb:` wrapper live in ttseval or as a thin script around
`ttseval matrix` (harness generality vs surface area); and whether the
residual deferred forms (`y media`, ordinals > 31) justify augmentation at
all once v5 numbers/phones/dates rows are green.
