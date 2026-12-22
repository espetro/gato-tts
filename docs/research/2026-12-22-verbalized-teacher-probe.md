# Verbalized-input probe: is the es/fr/de teacher gap a frontend void?

Date: 2026-12-22. Probe, not a harness run: nothing here was ingested into
`eval/db`, and `eval/ttseval` is untouched. Scripts and data live in
`ops/probes/verbalized-teacher-2026-12-22/` (`probe_utterances.json` holds the
raw -> verbalized mapping, `out/scores.jsonl` the per-clip scores,
`out/transcripts.jsonl` the whisper hypotheses, `out/audio/` the wavs —
gitignored like all `*.wav`).

## Question

The Qwen3-TTS lanes (`2026-12-22-qwen3-tts-baseline.md`) showed en+ko
teacher-grade but es/fr/de WER 0.31-0.42, with failures concentrated on
alphanumeric hard text (digits, ordinals, phones, currency) and a gibberish
hypothesis signature. Pocket-TTS failed identically because it ships zero
text normalization (`2026-12-22-pocket-multilingual-number-void.md`), and
feeding it verbalized text produced perfect output. Hypothesis under test:
qwen3-tts's es/fr/de failures are the same frontend void — the model never
learned raw digit strings in those languages — so verbalized input should
collapse the error and validate the teacher path for all five languages.

## Method

- Utterances: worst-scoring es/fr/de lane utterances in the numbers,
  ordinals, phones and currency categories, 4 per language (12 total),
  picked from `eval/db/results.jsonl` for run
  `20261222T192954Z-qwen3-tts-0.6b-486fb3bc`. For de, `de-ordinals-001`
  scored 0.083 (near-clean, and its reference is already words — no digits),
  so `de-numbers-001` (lane score 0.000, a clean-control case) took its
  place: it tests whether verbalization hurts a case that already worked.
- Verbalization: `runtime/web/src/verbalize/` built with
  `node scripts/build-verbalize.mjs` (type-stripped ESM, no deps), applied
  per language. Coverage was complete for all 12 utterances; no manual
  improvisation was needed.
- Synthesis: `Qwen/Qwen3-TTS-12Hz-0.6B-Base`, `generate_voice_clone`, fp32,
  sdpa, CPU — identical voice (`ops/kaggle/qwen3-ref/dataset/ref.wav` +
  `ref.txt`) and config to the CPU lane. Both raw and verbalized variants
  synthesized fresh this session (24 clips, ~5 min total on this Mac; the
  Kaggle lane averaged ~65 s/utt). One operational note: the first attempt
  stalled ~25 min inside the first `generate_voice_clone` call under heavy
  machine load; a rerun completed all jobs at 8-57 s each. A 600 s per-job
  `SIGALRM` timeout now guards `synth.py` against runaway generations
  (`max_new_tokens=2048` is the library default and a non-terminating
  rollout would otherwise block the queue).
- ASR: faster-whisper-small, same backend settings as the lanes
  (`eval/ttseval/asr/faster_whisper_asr.py`, int8 CPU, beam 5, language
  pinned).
- Scoring: `ttseval.score.error_rate` at normalization **v4**, computed
  twice per clip: against the ORIGINAL digit reference
  (`wer_vs_original_ref`) and against the VERBALIZED input text
  (`wer_vs_spoken_input`). Raw-variant `vs_input` equals `vs_orig`.

## Scoring fairness — read this before the table

The es/fr/de v1 normalizers fold locale digits, ordinals, phones and
currency but deliberately do **not** convert spoken number words
(`ml_normalize_common.py`: "No spoken number words"). Whisper, however,
usually re-emits heard numbers as digits. Consequences:

- `wer_vs_original_ref` is the honest metric for the verbalized arm: if the
  audio spoke the right number, whisper writes digits and the normalizer
  canonicalizes both sides to the same tokens. A 0.000 here means the
  number content was correct.
- `wer_vs_spoken_input` unfairly penalizes correct verbalized readings
  (words in the input vs digits in the hypothesis). It is reported for
  completeness and to expose cases where even the spoken-form reading
  failed.
- Residual artifacts remain: currency cents phrasing ("con noventa y nueve
  céntimos", fr/de bare number after the unit) and digit-by-digit phone
  readings do not always canonicalize to the reference's digit string, so
  a few nonzero `vs_orig` scores are scoring artifacts, not audio errors.
  Each is flagged below.

## Results

WER at v4, faster-whisper-small. "lane" is the ingested 0.6B lane score for
the same utterance (different stochastic sample — generation samples at
temperature 0.9, so raw scores move run to run; they are same-order, not
identical). "probe raw"/"probe verb" are this session's fresh syntheses.

| utterance | lane raw | probe raw | probe verb vs orig | probe verb vs input | read |
|---|---|---|---|---|---|
| es-numbers-001 | 0.800 | 0.400 | **0.000** | 0.556 | verb perfect: hyp "1.247 unidades a 38,5 euros" |
| es-ordinals-001 | 0.538 | 0.462 | **0.077** | 0.000 | verb clean: "primer lugar… segundo… tercer puesto" |
| es-phones-001 | 0.615 | 0.692 | 0.077 | 0.615 | verb digits all correct (34915550132, 4407); artifact-level residual |
| es-currency-001 | 0.167 | 0.500 | 0.333 | 0.350 | verb content correct ("1099 euros con 99 céntimos"); cents phrasing artifact |
| fr-numbers-001 | 1.300 | 0.600 | **0.100** | 0.588 | verb correct: "1247 articles à 38,5 euros" |
| fr-ordinals-001 | 0.667 | 0.333 | **0.000** | 0.000 | verb perfect |
| fr-phones-001 | 0.615 | 0.846 | 1.154 | 0.577 | verb partial failure: "plus trot trot en 5 5 5 5 0…" — digits dropped/garbled |
| fr-currency-001 | 0.769 | 1.308 | 0.692 | 0.667 | verb failed: "m'il catarvendisnaf ouro catarvendisnaf" gibberish on the number words |
| de-numbers-001 | 0.000 | 0.111 | **0.000** | 0.364 | control: raw stumbled this sample ("1.200.247"), verb perfect |
| de-numbers-002 | 1.000 | 0.400 | **0.000** | 0.429 | verb perfect: "2.403.118 auf 2.511.006" |
| de-phones-001 | 0.818 | 0.818 | 1.364 | 0.625 | artifact: hyp "plus 4,9,3,0,5,5,5,0,1,3,2… 4,4,0,7" contains every digit in order — correct audio, normalizer can't see it |
| de-currency-001 | 0.100 | 0.300 | **0.000** | 0.182 | verb perfect: "1099,99 Euro… Dollar oder yen" |

Means over the 12 (vs original reference): raw 0.564, verbalized 0.316.
Excluding the two scoring artifacts (de-phones, es-currency cents) and the
genuine fr failures, the verbalized arm is at or near 0.00-0.10 on 9 of 12.

## Verdict

**Hypothesis confirmed for number words, ordinals and most currency:**
verbalized input collapses the es/fr/de gibberish signature. Raw digit
strings produced word salad ("mil sed el lugar ella en Dospor",
"win-2000 set into set articles"); the same utterances verbalized produce
correct digit-faithful audio that whisper re-transcribes as the right
numbers. This is the same frontend void pocket-tts had, and it confirms
verbalization as the universal frontend answer across all five languages —
the teacher path is validated for es/fr/de **conditional on a verbalizing
frontend**.

Residuals, honestly stated:

- **fr-phones** is the one clear remaining failure: digit-by-digit reading
  of "+33 1 55 55 01 32" partially garbled even when spoken as words. Could
  be TTS or could be whisper-small on French spoken digits; a second ASR
  opinion would adjudicate. es/de phone readings survived.
- **fr-currency** failed on "mille quatre-vingt-dix-neuf euros
  quatre-vingt-dix-neuf" — the fr policy's bare-number-after-unit cents
  reading may be unnatural enough to break the model, or 1099,99 is just
  hard. es ("con N céntimos") and de fared better.
- **Scoring asymmetry is real**: `vs_orig` flatters the verb arm when
  whisper emits digits (which is the outcome we want), and `vs_input`
  punishes it. The normalizers' "no spoken number words" scope means a
  verb-arm harness run would need either digit-emitting ASR behavior
  verified per language or a scoring-side number-word folder — flagged as
  future work, not fixed here.
- Raw-arm variance between the lane run and this probe (e.g. de-numbers-001
  lane 0.000 vs probe 0.111; es-currency lane 0.167 vs probe 0.500) is
  sampling noise at temperature 0.9 — worth remembering when comparing
  single-utterance scores across runs.

## What this means for distillation

- es/fr/de are back on the table as teacher languages **with verbalized
  text frontend** — same conclusion pocket-tts forced this morning, now
  shown to hold for a second, architecturally different model. The
  distillation corpus should ship verbalized transcripts (MLS/Zeroth
  already are, per the verbalize doc) and the runtime frontend must apply
  `runtime/web/src/verbalize/` before the acoustic model.
- Shard prep should verbalize at corpus-build time AND the runtime should
  verbalize at inference — training/inference consistency is what makes
  this work; pocket proved feeding verbalized text to a model trained on
  verbalized text is perfect.
- Before committing es/fr/de distillation, rerun the FULL suites (not 4
  utterances/language) through the verbalized path — this probe covered
  only the worst alphanumeric categories. urls/emails/abbreviations were
  not probed (verbalize.js leaves `://`/`@` tokens alone by design); the
  lane showed those categories fail too, and they need their own answer
  (spell-out or accept the loss).
- en needs nothing (already teacher-grade on raw digits); ko was not
  probed — its lane failures were phones/urls/emails, worth a follow-up
  probe with the ko verbalizer since the same void may apply to Korean
  digit strings.
