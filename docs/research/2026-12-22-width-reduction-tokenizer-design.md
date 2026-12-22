# Width reduction and unified tokenizer: design for the two MoE prerequisites

Date: 2026-12-22. Design only — nothing implemented. Reads:
`docs/research/2026-12-22-moe-composition-design.md` (this doc's parent),
`~/Documents/tiny-tts-stack.md`, `~/Documents/tiny-tts-iteration-plan.md`,
`~/Documents/tiny-tts-adversarial-report.md`, `docs/decisions.md`,
`docs/research/2026-12-22-ko-student-prerequisites.md`,
`docs/research/2026-12-22-decoder-probe-{design,verification}.md`,
`docs/research/2026-12-22-qwen3-tts-tokenizer-recon.md`, and the pinned fork
(`796abfa0037a4172e9334566b3cfbf6df8eec240`). Every number below is measured
or computed from a cited config; assumptions are marked.

## 1. Width reduction: what the byte budget demands

### The real size of what trains today

The per-language proof/scale-up shards fine-tune the released Pocket
architecture unchanged (`training/pocket.py:171-247`, model_overrides `{}`).
From `pocket_tts/config/spanish.yaml:25-37` at the pin:

- transformer: `num_layers: 6`, `d_model: 1024`, `hidden_scale: 4` (FFN 4096),
  `num_heads: 16`. Per layer: attention qkv+out = 4·1024² ≈ 4.19M params,
  FFN = 2·1024·4096 ≈ 8.39M params → ≈ 12.6M/layer → **≈ 75.5M params for
  the backbone**.
- text embedding `lookup_table`: `n_bins: 4000 × dim 1024` = **4.1M params**.
- flow head `SimpleMLPAdaLN` depth 6, dim 512 over the 32-d latent interface
  (`builders.py:160-168`) — small, low single-digit M.
- So flow_lm ≈ **80M params** ≈ 320 MB fp32, and at packed int4 (0.5
  B/param) ≈ **40 MB**. The Mimi decoder adds ~10.3M params (codec audit,
  cited in the tokenizer recon doc).

A ~3 MB per-language shard at int4 has room for **≈ 6M params** (decoder probe
packing evidence below: packed bytes ≈ budget, compression saves only 8-12%).
The released architecture is therefore **13× over the per-language shard
budget**; width reduction is not a tuning choice, it is the difference between
the training shape and the shipping shape.

### The target shape, computed

The stack doc's band ("6-layer width-256 flow transformer, feed-forward 768 to
1024, sub-10MB after quantization") computes as:

| component | params at width 256, 6 layers, FFN 1024 | int4 packed |
|---|---|---|
| backbone/layer (4·256² attn + 2·256·1024 FFN) | ≈ 0.79M | — |
| backbone, 6 layers | ≈ 4.7M | 2.4 MB |
| embedding table 4000×256 | 1.0M | 0.5 MB |
| flow head + input/speaker projections | < 0.5M (est.) | < 0.25 MB |
| **flow_lm total** | **≈ 6M** | **≈ 3.0 MB** |

That lands exactly on the ~3 MB shard budget with the Kitten Pico precedent
(3.97 MB int4, adversarial report §1) as external calibration, and Kyutai's
1.9M-param CALM research models (WER 1.27% after ReFL, adversarial report
§2.6) as evidence the flow-matching family functions at this scale. Capacity
cost is real: 6M vs 80M params is where the quality risk lives, and it is why
the stack doc pairs the width band with **distillation from a large teacher**
rather than cold-start training ("warm-started structured reduction beats
searched or cold-started small architectures", adversarial report §2.9).

### Training-time change, post-training compression, or both

**Both, sequenced.** They are different mechanisms with different evidence:

1. **Width distillation (training-time, unbuilt).** Minitron-style: prune the
   teacher width, warm-start the student, retrain with the distillation loss.
   The fork ships depth distillation (`training/configs/depth_distill.yaml`,
   `builders.py:99-101` copies the flow head and non-backbone weights) but
   **no width path** — the stack doc lists "width pruning or width
   distillation" under "What Pocket does not give us" as project code. This is
   the milestone-3 stack item ("Implement the missing width-reduction
   experiment behind a config flag"). It defines the trunk that everything
   later (per-language shards, shared trunk, merge probe) is built from.
2. **int4 QAT (post-training, unbuilt).** Kitten's evidence (adversarial
   report §2.8): int4 with quantization-aware distillation nearly matches
   fp32; PTQ alone audibly degrades. The decoder probe measured the same
   direction: int4 fake-quant without QAT had a measurable WER cost
   (`2026-12-22-decoder-probe-design.md:83`). QAT lands after the width
   recipe exists, per language.

### What the decoder probe implies for int4 packing

Two measured facts from `2026-12-22-decoder-probe-verification.md:47-59`:

- **Packed 4-bit storage is mandatory.** A fake-quantized model *stored as
  fp32* brotlis to 3.30 MB — over the ~3 MB budget — while the same params
  packed at 4 bits are 1.63 MB raw. Weight entropy barely changes under
  quantization (recon doc: fp32→brotli saves only 8-12%), so budget arithmetic
  must use **packed raw bytes, and brotli on top saves almost nothing**. Any
  width-reduction design whose output format is "int4 values in an fp32
  container" doubles the artifact for zero quality gain.
- **The table is a third of a tiny model.** At decoder-probe xs scale the
  embedding/codebook table was 1.05M of 3.27M params (32%). At our width-256
  shape the 4000-entry table is 1.0M of ~6M (17%) — and it is the exact
  per-language delta in the embedding-experts composition, so it is the one
  component that should *not* be crushed by quantization; keep it at int8
  (Kitten's "sensitive ~1% at int8" pattern, adversarial report §2.8).

## 2. Unified multilingual tokenizer

### What exists today

Three different tokenizer realities: es/fr/de reuse the **released upstream
per-language tokenizers** (`FINETUNE_LANG_CONFIGS` +
`reset_text_embedding=False`, `training/pocket.py:171-230`); ko has a
project-trained sentencepiece (`training/assets/ko/ko_tokenizer.json`, unigram
vocab 4000) committed with a full provenance sidecar
(`2026-12-22-ko-student-prerequisites.md:5-16`). The ko spec is the fork's
own `training/scripts/train_tokenizer.py` defaults, which "reproduce the
released tokenizers' spec exactly": unigram, vocab 4000,
`character_coverage 0.9995`, `normalization identity`,
`byte_fallback=True`, `split_digits=True`, `max_sentencepiece_length 6`
(`train_tokenizer.py:75-91`). That spec is the natural basis for the unified
tokenizer — it is already validated id-identical through the fork's converter
(22,743 texts, ko doc §1).

### Requirements

- **Vocab 4000 stays.** `n_bins: 4000` is baked into every released config's
  `lookup_table` and asserted by both tokenizer wrappers
  (`text_conditioner.py:31-33,62-64`); keeping 4000 means the unified
  tokenizer drops into existing configs with only a `tokenizer_path` change,
  exactly as the ko override does (`builders.py:31-51`).
- **Script coverage is byte-fallback's job.** The ko tokenizer holds 1,091
  single-syllable hangul pieces + 271 multi-syllable + 256 byte-fallback
  pieces, zero jamo (ko doc §1); the corpus used 1,202 distinct syllables and
  the uncovered 111 encode losslessly as UTF-8 byte triples. A shared
  4000-vocab across latin+hangul will necessarily dedicate fewer pieces per
  script; `byte_fallback=True` guarantees *coverage* is never the failure
  mode. The real risk is **fertility** (pieces per word grows → longer token
  sequences → more compute per utterance and a harder conditioning problem),
  and it must be measured per language, not assumed.
- **Merge semantics with `reset_text_embedding`.** Under a unified vocab, row
  i of the embedding table means the same piece in every language, which is
  precisely the precondition for the embedding-experts composition (MoE doc
  §1b1) — the shared trunk can keep one table while per-language deltas become
  optional rather than mandatory. Cross-language fine-tunes onto a
  unified-table model keep `reset_text_embedding=False` (ids already mean the
  right things); resets are only for vocab switches, and after unification
  there are none. This *simplifies* the ko-style path away.
- **Corpus.** The stack doc's tokenizer plan: collect normalized transcripts
  across en/es/ko/fr/de, train one unigram at 4000, convert exactly, test
  round-trip per language and per script, **freeze before multilingual
  training**. Companion docs are silent on the train/dev text weights per
  language — the design choice is to weight by the shard manifests' actual
  transcript mass (so fertility is optimized for the training distribution),
  with hardtext suites included as a coverage floor (ko doc did exactly this
  for its coverage check).

### Does unifying invalidate the in-flight proof matrix?

**No, with one rule.** Eval scores audio against fixed references; the v5
normalization is pinned and language suites are append-only (hard rule 5).
Per-language proof rows stay comparable regardless of what tokenizer trained
the model, because comparability lives at the WER/CER layer, not the token
layer. The rule: **a unified-tokenizer model is a new model identity** (new
`model` value, new config hash in run rows), never a re-label of per-language
proof runs. The in-flight es/fr/de/ko proofs and scale-ups keep their own
tokenizers to completion; the unified tokenizer enters through *new* runs
(merged or reconciled), so no running work is invalidated and no row is
rewritten.

### Migration path

1. Train the unified tokenizer with the fork's script at its defaults on the
   five-language transcript pool (CPU, hours at most, same shape as the ko
   tokenizer work).
2. Verify: id-identical round-trip through `convert_tokenizer.py`'s own
   check; per-language and per-script fertility table vs the per-language
   tokenizers; hardtext coverage floor.
3. Freeze (stack doc gate) and commit with a provenance sidecar mirroring
   ko's.
4. New runs only: the width-distilled trunk trains with the unified
   tokenizer from the start, so the trunk, the tokenizer, and the embedding
   table are co-designed rather than migrated.

## 3. Interaction and ordering

The parent MoE doc named width reduction and the unified tokenizer as the two
prerequisite builds; their dependency structure is:

1. **Width reduction first.** It defines the shared trunk that every
   composition option divides up; it is also the long pole (new training
   code + GPU time). The merge-time probe is only shipping-relevant at the
   reduced width — probing at d1024 would measure a composition shape that
   can never ship.
2. **Unified tokenizer second** — with a sharp boundary: it **gates the
   embedding-experts artifact but not the merge probe**. The probe keeps each
   language's own embedding table under its own tokenizer (that is the whole
   point of the `conditioner.embed.*` seam), so the probe runs fine on
   per-language tokenizers; the *single-artifact* (b1) composition, where one
   shared table is indexed by one vocab, cannot start before unification.
3. **Merge probe after both scale-up readouts and the reduced trunk exist**
   (MoE doc §4 prerequisites 1 and 4), since its verdict decides whether
   composition happens at merge time or needs training-time reconciliation
   (SPRI-style), which in turn decides whether the unified tokenizer needs a
   reconciliation-pass data mix designed for it.

## 4. What can be proven now vs what waits

**CPU / cheap, before scale-up readouts:**

- **Exact byte calculator from configs.** Parameter and packed-int4 byte
  counts generated from the pydantic configs (stack doc: "Exact parameter and
  byte counts must be generated from configs rather than estimated by hand")
  — this doc's table becomes a test, not arithmetic by hand.
- **Tokenizer fertility/coverage probe.** Train candidate unified tokenizers
  at 4000 on the transcript pool already harvested in the shard manifests;
  measure pieces-per-word and OOV-byte rate per language against the
  per-language baselines. Pure CPU, hours. This de-risks the largest
  tokenizer unknown (fertility) before any GPU work depends on it.
- **Packed-int4 sizing of the released flow_lm.** Fake-quantize + pack the
  released spanish weights on CPU and measure real bytes (the decoder-probe
  caveat applied to our actual tensor mix — table, norms, head sensitivities).
- **Width-prune load-and-forward smoke.** Prune width on CPU/MPS per the
  Apple Silicon debugging gate shape (tiny shard, ten steps, memory bounded)
  to validate the mechanical seam (which tensors are width-indexed, what the
  head interface does) before writing the training path.
- **Merge arithmetic at d1024.** The es/fr average-trunk + per-language-table
  merge is pure safetensors math; a CPU forward sanity check (does the
  averaged trunk produce finite latents at all) is cheap, though its *score*
  needs GPU ASR lanes and is not CPU-provable.

**Genuinely waits:**

- Width-distillation training quality numbers (GPU; after the scale-up
  readouts confirm the shard recipe, per the MoE doc prerequisites).
- The int4 QAT loop and its WER cost at flow-LM scale (needs the width recipe
  first; decoder probe only measured reconstruction-style training).
- Any reconciliation/multilingual-mix training and its per-language WER gating
  (needs width reduction + unified tokenizer + scale-up readouts).
- The shipped-codec byte interaction is **not** settled by this doc: the Mimi
  decoder (~10.3M params ≈ 5 MB packed int4) does not fit the ~3 MB headroom
  (recon doc), so the Qwen3 distilled-decoder track (xs 1.6 MB packed, decoder
  probe §5) is the byte-compatible composition partner; the width-reduced
  flow_lm + xs-class decoder + per-language tables lands near **6.5-7.5 MB
  packed**, inside a 10 MB brotli transfer budget, while the Mimi path does
  not — an input to the codec gate, recorded here as an interaction the
  companion docs did not spell out.
