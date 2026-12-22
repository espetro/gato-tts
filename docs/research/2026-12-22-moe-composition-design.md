# MoE composition design: from per-language shards to one artifact

Date: 2026-12-22. Design only — nothing here is implemented. Reads:
`~/Documents/tiny-tts-adversarial-report.md`, `~/Documents/tiny-tts-stack.md`,
`~/Documents/tiny-tts-iteration-plan.md`, `docs/decisions.md`,
`training/pocket.py`, `docs/research/2026-12-22-scaleup-shard-plan.md`, and the
pinned pocket-tts fork at `796abfa0037a4172e9334566b3cfbf6df8eec240` (file:line
citations below are into that checkout). Every architecture claim is tied to
code; where the companion documents are silent, this doc says so.

## 0. The composition problem, stated against the real numbers

The shipping shape is not what is training today. The per-language proof and
scale-up shards (`training/pocket.py:171-247`, scale-up plan) fine-tune the
released Pocket architecture — 6 layers, d_model 1024, hidden_scale 4
(`pocket_tts/config/spanish.yaml:25-32`), which is roughly 75M backbone
parameters plus a 4000×1024 text embedding table and the Mimi codec. At int4
that is ~40 MB per language: five languages do not fit any plausible budget.
The stack doc's shipping band is a width-256-class flow transformer
(`tiny-tts-stack.md` "Architecture envelope": "A 6-layer width-256 flow
transformer … is the plausible size band for a sub-10MB artifact after
quantization"), and the eval matrix already prices the market reference at
~4 MB per language (Kitten Pico 3.97 MB int4, adversarial report §1). So the
MoE question is really: **how do five width-reduced distilled students share
parameters so the total artifact stays near 10 MB, without losing more than
~20% relative WER per language** (the M5 gate, iteration plan).

Two facts from the companion documents bound every option:

- **Per-language capacity wins at this size.** The adversarial report (§2.3)
  is explicit: "A single 4MB model trained on 8 languages will lose to a 4MB
  model trained on one language every time on quality per language", and
  Kitten's own product structure (per-language shards, one checkpoint per
  language, shared runtime/tokenizer) is the market-tested evidence. The
  iteration plan's M5 nonetheless commits to a single-file hard-routed
  artifact ("shared trunk, per-language experts initialized from the shard
  training, deterministic language-tag routing"), with the per-language-shard
  lazy-download layout as the named fallback.
- **There is no MoE machinery anywhere in the current stack.** The upstream
  `FlowLMModel` (`pocket_tts/models/flow_lm.py:67`) has no language-id
  conditioning, no router, no experts — grep for `router|expert|lang_id` in
  `pocket_tts/models/` finds only the `language=` argument of
  `tts_model.py:295`, which selects a config file, not a model parameter. Any
  expert-based composition is new model code, new training code, and new
  runtime kernels.

## 1. The real options

### (a) Per-language shards + runtime language router

Separate checkpoints per language; the runtime picks the shard by a language
tag and lazy-downloads it. The router is application code (which shard to
fetch / load), not model code.

- Fits the constraints trivially: each shard is a full quality-per-language
  budget; the ~3 MB shard budget is spent entirely on one language; WASM,
  CPU-first, streaming are unchanged because each shard is exactly the model
  the runtime already runs.
- Implementable today: the eval matrix already runs released per-language
  Pocket weights this way (`eval/ttseval` adapters, M0 baseline matrix), and
  the M1 runtime's artifact layout already supports lazy per-language
  download (iteration plan M5 fallback: "the artifact layout already supports
  it").
- Cost: no cross-language sharing. Five languages at ~3 MB is 15 MB of model
  content — but only ~3 MB transfers per user if the runtime downloads
  per language. The 10 MB "single file" product claim dies; the M1 byte-budget
  decision (`docs/decisions.md`, transfer-size gate) measures per download, so
  a lazy layout stays inside the spirit of the budget but not the letter of
  "single file under 10 MB total" (M5 gate).

### (b) Shared trunk + per-language experts, merged into one artifact

One backbone, small per-language parameter sets, deterministic tag routing.

Two sub-shapes matter because they differ wildly in build cost:

- **(b1) Embedding-table-only experts.** Share the entire distilled trunk
  (transformer + flow head + conditioner projection + codec decoder); keep
  one text-embedding lookup table per language. The fork already isolates the
  table as `conditioner.embed.*` — it is exactly what `reset_text_embedding`
  drops and re-learns on a language switch
  (`training/modules/builders.py:204-220`, `training/pocket.py:322-327`), so
  the per-language delta *is* a well-defined, extractable tensor set. At the
  width-256 band, a 4000-entry table is 4000×256 ≈ 1M params ≈ 0.5 MB int4
  per language; a ~6M-param shared trunk is ~3 MB int4 shared. Five languages
  ≈ 5.5–6 MB plus the shared codec: fits 10 MB with headroom.
- **(b2) Transformer-level experts** (the M5 text: "per-language experts
  initialized from the shard training… shared expert in every layer"). This
  means replacing FFN blocks (or attention projections) with routed expert
  sets plus a shared expert, SPRI-style, then a "light reconciliation pass on
  a multilingual mixture with WER gating per language" (M5). Nothing upstream
  supports this: the transformer is a plain pre-norm stack, the flow
  transformer is instantiated whole from config, and the runtime kernels are
  dense GEMM. This is the largest build of the three options by a wide
  margin, and the only one that needs new inference kernels (a routed expert
  GEMM on WASM/WebGPU) — the stack doc warns off new kernels lightly
  ("Patch it only when our checkpoint shape, tokenizer, or packaging requires
  it").

The preconditions for any (b) are the same and are not met yet: a **unified
multilingual tokenizer** (the stack doc's tokenizer plan — collect all five
languages, one sentencepiece unigram, vocab 4000, "freeze the tokenizer
before multilingual training starts"; today es/fr/de each load a *released
per-language* tokenizer, `training/pocket.py:171-175,230`, and ko loads a
committed separate one), and a **distilled width-reduced trunk to share**
(stack doc "What Pocket does not give us" item 1: width pruning is unbuilt;
only the scaffold/config path exists). Without the unified tokenizer the
shared trunk conditions on incompatible token ids — the exact problem
`reset_text_embedding=True` exists to solve (`training/pocket.py:279-281`).

### (c) One multilingual student on the mixed shard

Train a single model on the concatenated es+fr+de+ko+en manifests with the
existing presets. Implementable today in the narrow sense — the dataloader
takes one manifest, and a char/unigram 4000-token tokenizer could in
principle span the scripts. But:

- There is no language conditioning to learn (`flow_lm.py` — nothing to
  condition on), so language must be inferred from the text stream itself.
  That works for script-distinct languages (ko Hangul vs Latin) but es/fr/de
  are the same script with overlapping vocabularies; a 256-wide, ~6M-param
  trunk splitting capacity five ways is precisely the "single dense
  multilingual model" the adversarial report §2.3 predicts loses to
  per-language shards.
- The adversarial report and the iteration plan both already decided against
  this shape for v1 (§2.3; M5 chooses hard routing over a dense multilingual
  model). No new evidence is cited here to reopen it.

## 2. What the training architecture actually permits today

Cited against the pinned fork:

| Capability | Status | Evidence |
|---|---|---|
| Per-language fine-tune of a released checkpoint | Works today | `finetune.yaml` recipe; `build_lang_finetune_args` (`training/pocket.py:178-247`); `start_from_pretrained` + strict partial load at `builders.py:210-220` |
| Cross-language fine-tune with text-embedding reset | Works today | `finetune_language.yaml`; `builders.py:204-208` drops `conditioner.embed.*` and asserts the only missing keys are the dropped embedding (`builders.py:218-220`); ko preset uses exactly this (`training/pocket.py:299-383`) |
| Extract a per-language delta (embedding-only expert) | Works today, manually | the dropped/excluded key set is exactly `conditioner.embed.*`; everything else loads strict — the delta is well-defined by construction |
| Depth/width shrinking of the trunk | Only depth is upstream; width is unbuilt | `depth_distill.yaml` exists; stack doc "What Pocket does not give us": "width pruning or width distillation" is project code, not config |
| Shared-trunk multi-expert (MoE) transformer | Does not exist | no router/expert code in `pocket_tts/models/`; transformer built whole from config |
| Mixed-manifest multilingual training | Technically runs | single `train_jsonl` in `DataArgs`; but no language conditioning exists to exploit |
| Export of a merged/selectable artifact | Partially | `export_pocket_safetensors` (`training/pocket.py:567-573`) exports one fixed `flow_lm + mimi`; a merged artifact with per-language tables needs a new export/select convention the runtime also understands |
| Runtime routing of experts | Only whole-model selection exists | M1 lazy per-language shard download; no in-model routing |

Concretely: **(a) is shippable today with zero training changes; (c) runs today
but contradicts standing decisions and the evidence; (b1) is the cheapest
composition that produces one artifact, but needs the unified tokenizer and a
width-reduced trunk that do not exist yet; (b2) is the M5 end-state and needs
real model, training, and runtime-kernel work.**

The natural reading of the milestone sequence is therefore: **M5's
hard-routed artifact should default to (a) as the fallback it already names,
and target (b1) as its composition, treating (b2) as a stretch goal that
proceeds only if (b1)'s reconciliation data shows per-language WER within the
20% gate cheaply.** The iteration plan's own fallback clause supports this
reading ("if reconciliation destroys per-language quality, ship the same
weights as per-language shards with lazy download").

## 3. How a routed/merged model is scored in ttseval

The harness is model-agnostic by design: M0's deliverable is "a harness that
takes a WAV-producing function and returns a scored report", and every
baseline is an adapter around an artifact (`eval/ttseval` synth adapters). A
composed model therefore enters eval as one adapter whose synthesize call
takes the utterance's language from the utterance id (suites are per-language;
utterance ids carry the language prefix, e.g. `es-numbers-001`) and applies
the deterministic tag route. Consequences:

- **Suite integrity is untouched.** Scoring consumes audio; references,
  normalization (v5, pinned) and thresholds do not change. No utterance is
  edited; if routing needs new probe utterances (e.g. code-switching across
  languages to test the router boundary), they are *new ids*, per hard rule 5.
- **Cross-time comparability** holds the same way any model change holds it:
  the composed model is a new `model` value (e.g. `pocket-moe-v1`) with its
  own run rows, and per-cell comparison against the mono-lingual shard scores
  is exactly the M5 gate ("per-language WER within 20% relative of the
  mono-lingual shard scores from the same recipe"). The eval database is
  append-only and keeps shard rows intact, so the comparison is a query, not
  a re-score.
- **The gate needs one addition**: a per-language routing-report check — for
  every utterance row of a given language, the synthesize call must have used
  that language's route. With deterministic tag routing this is a property of
  the adapter and can be asserted in the adapter's own metadata (route log in
  `extra`), not a harness change.
- **Nothing-grades-itself**: the composed artifact's shards are trained by the
  same pipeline that produced the scored shard rows, but the composition step
  (merge or reconciliation) is new code and its output must be scored by the
  unmodified harness path — which the design above preserves.

## 4. Sequencing and the cheapest informative experiment

**Prerequisites before MoE work starts** (all gates, not preferences):

1. **Scale-up readouts for es/fr/de** (in flight): per-language WER trajectories
   at 24 h of speech, proving the shard recipe before any composition spends
   effort on top of it. The German reservoir build is the riskiest leg
   (scale-up plan risks section).
2. **ko proof readout**: ko is the only language on the cross-language recipe
   (`reset_text_embedding=True`, new tokenizer); its proof run de-risks the
   embedding-extraction path that (b1) depends on. The stack doc flags Korean
   as "the thinnest clean-data case".
3. **Codec decision settled** (`docs/decisions.md`, dual-track): the shared
   decoder is the biggest shared parameter block; composition math differs
   between Mimi+attribution and the Qwen3 code-space track, and the Mimi
   latent interface (`inner_dim: 32`, `spanish.yaml:40`) is what the width
   reduction must preserve.
4. **Width reduction built and gated** (stack doc execution item 10; M3): the
   ~3 MB shard and any shared trunk are impossible at d1024. Until the
   width-256 band has a measured WER number, composition is arithmetic on
   hypothetical artifacts.
5. **Unified multilingual tokenizer frozen** (stack doc tokenizer plan): the
   preconditions for a shared trunk; also the trigger for "multilingual
   training starts" in the stack doc's own ordering.

**Cheapest informative first experiment** (design-only recommendation, ~1–2
days, no new training): a **merge-time composition probe on existing
checkpoints**. Take the es and fr scale-up (or proof) fine-tunes — same
architecture, same dims — and in safetensors space (a) average the shared
backbone weights, (b) keep each `conditioner.embed.*` table under its
language tag, then score both language halves through ttseval as one artifact
with a tag router. Two caveats make the result readable either way: es/fr warm
started from *different released weights* (`spanish.yaml` vs `french.yaml`
weights_path), so this is a deliberately hard case for naive averaging — if
per-language WER survives merging, training-time composition (b1) is very
likely safe; if it collapses, that is the M5-critical datapoint that
composition must happen during training (SPRI-style reconciliation) and not at
merge time, and the fallback (a) is confirmed as the ship shape. The probe
reuses only `export_pocket_safetensors`-shaped files, the existing adapters,
and the append-only database; it invalidates nothing and trains nothing.

## 5. Recommendation summary

- Ship-shape default: **(a) per-language shards + lazy download** — the M5
  fallback, implementable today, consistent with the adversarial report §2.3.
- Composition target once prerequisites 3–5 land: **(b1) shared distilled
  trunk + per-language embedding-table experts with tag routing** — the
  smallest build that yields a single artifact near 10 MB, exploiting exactly
  the `conditioner.embed.*` seam the cross-language recipe already defines.
- **(b2) transformer-level MoE** only after (b1) reconciles within the M5 20%
  gate; it is the only option requiring new inference kernels, which the
  stack doc treats as a last resort.
- Do not pursue (c); it is contradicted by both companion documents and the
  capacity evidence, and the architecture gives it no language conditioning
  to work with.
