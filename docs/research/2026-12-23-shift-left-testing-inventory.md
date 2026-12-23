# Shift-left testing inventory for tiny-tts training

Research subsession output, 2026-12-23. Context: the void-training incident
(`docs/research/2026-12-23-void-training-incident.md`) and the es conditioning incident burned
Kaggle GPU time on defect classes that cheap local tests catch. This doc inventories the
shift-left landscape (primary sources cited), answers five questions, and recommends a concrete
gate lattice ordered by cost. Existing lattice it stacks on: construction-time loud failures
(`training/pocket.py ensure_mimi_encoder`), latent-validity preflight (playbook §b), in-run
ear-check samples, harvest-side whisper gate (`ops/check_train_samples.py`), pre-registered
readout expectations.

## Q1. Data validation frameworks — what exists for audio+transcript pairing

**Tabular frameworks — REJECT (don't adopt).** Great Expectations, pandera, whylogs, deepchecks
are built for tabular/structured batches. Our unit of data is a (wav, transcript, voice-prompt)
triple with derived latents; nothing they check (schema, nulls, distributions of columns) maps to
"does this audio match this transcript". If we wanted their ergonomics, ~60 lines of Python over
our manifest covers the schema/nulls/uniqueness subset that applies. Verdict: copy the *idea*
(manifest schema checks as code), adopt no tool.

**Speech-specific — the real answers:**

- **NeMo Speech Data Processor (SDP)** — NVIDIA's YAML-pipeline tool for speech dataset curation:
manifest-level validators, duration filters, text normalization checks, dedup. Powerful but
opinionated to NeMo manifests/toolkit; we don't use NeMo. ADOPT the *operations list* (per-entry
audio duration, sample rate, transcript emptiness/normalization, duplicate detection) as a
hand-rolled manifest linter over our shard manifests.
- **NeMo manifest conventions** ([docs](https://docs.nvidia.com/nemo-framework/user-guide/24.12/nemotoolkit/tts/datasets.html)):
simple JSON-lines manifests with enforced invariants (no blank lines, entry count == file count).
Cheap to copy verbatim — our shardprep already writes manifests; add the invariant checks.
- **Forced alignment as transcript-audio validation** — Montreal Forced Aligner (MFA) is the
canonical tool ([state-of-2026 survey, arXiv 2606.18466](https://arxiv.org/html/2606.18466));
WhisperX does ASR+forced alignment for word timestamps. Heavy for a gate. Cheaper equivalent
that catches the same class (misalignment/corruption): **ASR back-transcription CER** — run a
small local ASR (faster-whisper small / whisper.cpp) over a random sample of pairs, require
CER ≤ threshold against the manifest transcript. One-time per shard, CPU-minutes. ADOPT this,
skip MFA for gating.
- **Serious-speech-codebase practice**: NeMo recipe pipelines validate manifests and run curation
filters before training (SDP/Curator); coqui-ai-TTS keeps dataset formatters + analyzers
(idiap/coqui-ai-TTS); espnet recipes generate stats and small dry-run configs first. Common
denominator: **manifest lint + small dry-run + stats, all pre-training**. That is the pattern we
should formalize, not any specific framework.

## Q2. Smoke-test patterns — and which defect classes each actually detects

Sources: [Karpathy, "A Recipe for Training Neural Networks" (2019)](https://karpathy.github.io/2019/04/25/recipe/),
the canonical reference every mature repo's advice derives from (initial-loss sanity,
overfit-a-batch); [Humbatova et al., "Taxonomy of Real Faults in Deep Learning Systems" (arXiv 2010.12567)](https://arxiv.org/abs/2010.12567)
for fault-class grounding; ml-debug skill collating the standard checklist. These patterns are
real practice in mature OSS (torchtune/torchtitan carry overfit-one-batch and grad-norm checks),
not just blogware — but they are optimization- and wiring-tests, **not semantic tests**.

Critical analysis for our defect classes — would an overfit-one-batch test have caught the es
conditioning destruction?

| Smoke test | What it verifies | Detects | Misses |
|---|---|---|---|
| Overfit-one-batch (8 samples → ~0 loss) | forward/backward/optimizer wiring, capacity, loss implementation | mis-wired conditioning input (text never reaches the model — loss can't fit paired variation), label/pairing scramble *if* the samples differ in text-audio pairing, alignment corruption that breaks the pairing | **text-ignoring memorization**: with 8 fixed (text, voice, audio) triples, the model can drive flow loss to ~0 while conditioning on voice-prompt audio alone — text is unidentifiable. Also degenerate targets (void incident: zero latents fit trivially). |
| Initial-loss sanity (flow-matching loss ≈ expected base value) | loss scale/labeling errors | wrong loss normalization, target scaling bugs | everything downstream of data validity |
| Gradient-flow probe (all params get nonzero grad) | frozen-by-accident modules, detached graphs | a text-embedding that silently requires_grad=False | a *connected-but-uninformative* path (gradients flow; text carries nothing) |
| Activation/latent statistics (variance, dead-rate) | data pipeline sanity | zero-encoder weights (void incident), dead codec, NaN inputs | misalignment, leakage |
| **Text-swap metamorphic probe** (synthesize same voice with texts A/B; outputs must differ; ASR(A-synth)≈A) | **that the model uses text at all** | **conditioning destruction, voice-prompt leakage, alignment corruption — our actual incident classes** | none of the above wiring issues |

Conclusion: overfit-one-batch is worth having (10 lines in the pilot) but **the direct
conditioning test is the text-swap probe**: after any short training segment (or on any
checkpoint), synthesize a fixed voice with ≥2 fixed sentences, assert (a) outputs differ
(acoustic distance), (b) ASR of each synthesis matches its intended sentence within a WER ceiling.
This is exactly the "3-minute post-training prose probe" that would have caught the es incident
locally. It also composes with our dual-ASR control lanes already in ttseval.

## Q3. Property-based / metamorphic testing for ML — who does this

Metamorphic testing (MT) is the established answer to ML's oracle problem — Xie et al. 2011
([PMC3082144](https://pmc.ncbi.nlm.nih.gov/articles/PMC3082144/)), 500+ citations; applied to
audio ML in e.g. [MTAM for audio content moderation (arXiv 2509.24215)](https://arxiv.org/abs/2509.24215)
(14 metamorphic relations over ASR/TTS outputs) and surveyed across 138 ML-testing papers
([Zhang et al. 2022 taxonomy](https://www.researchgate.net/publication/372731575)). Applicable
relations for a TTS trainer, cheapest first:

1. **Text determinism**: same (text, voice, seed) → outputs correlate (per-frame cosine / mel L1 below threshold). Catches sampler nondeterminism masquerading as quality.
2. **Text sensitivity (the conditioning MR)**: change text, output must change; zero/shuffle text tokens, ASR-vs-intended must degrade measurably. Direct conditioning test; ~3 min per checkpoint on CPU.
3. **Transcript round-trip**: synthesis of manifest text → ASR transcript ≈ manifest text (WER ceiling). End-to-end semantic oracle, no human listener.
4. **Length monotonicity**: longer text → longer audio within tolerance. Causal sanity on duration modeling.
5. **Perturbation invariance**: add mild Gaussian noise to latents at train time → loss shouldn't explode; catches brittle conditioning scales.

Who does this in practice: almost nobody *in training pipelines* — MT papers target model
validation; training repos use Karpathy-style smoke tests. That is our opportunity: the gate
lattice below is mostly metamorphic relations bolted onto existing harness pieces (ttseval ASR
backends, check_train_samples.py). No framework needed — hypothesis/PBT buys generators and
shrinking we don't need for 5 fixed relations over a fixed sentence set.

## Q4. How OSS audio/ML repos structure shift-left CI (GPU-less)

- **coqui-ai-TTS** (idiap fork): `tests/` with tiny dummy configs and CPU-marked tests; dataset
  formatters covered by unit tests. Pattern: **tiny-model fixtures, CPU-only marks**.
- **espnet**: recipe-driven CI running tiny configs end-to-end on CPU; egs e2e tests at toy scale.
  Pattern: **the smallest possible full pipeline run is itself a CI test**.
- **mlx-examples**: example-level smoke scripts per model (load, forward one step) — cheap per-example CI.
- **unsloth / axolotl**: unit + integration tests around patched training paths, tiny HF models
  as fixtures; heavy training not in CI.
- **pytorch ecosystem** generally: `torch.utils._device` CPU determinism tests, overfit-one-batch
  in torchtune recipes.

Common structure worth copying: (a) a `tests/` tier of CPU smoke tests that run in seconds
(we have `.venv/bin/pytest eval/tests -q` — extend, don't fork); (b) tiny fixtures committed to
the repo (10-second wavs, 20-line manifests); (c) golden-value pins (loss value at step 1 under
fixed seed — we already snapshot RNG state in the pilot); (d) gates that are scripts with exit
codes (check_train_samples.py shape), invocable from pre-push and from Kaggle bootstrap alike.

## Q5. Defect-class → cheapest-test mapping (from our incident history)

| Defect class | Cheapest catching test | Cost | Gate position |
|---|---|---|---|
| Zero/stripped codec weights (void incident) | Construction-time all-zero tensor audit + latent-variance assert on one encoded clip (`ensure_mimi_encoder` + one `encode → var(latent)>0`) | ~0 min (exists) + <1 min | pre-training (construction + preflight) |
| Wrong-weights twin (provenance) | Tensor-by-tensor hash audit vs committed stock, not layout compare (incident lesson 2) | <1 min | pre-training |
| Dataset mount/path errors | Manifest linter: entry count == file count, every file decodes, durations in range, sample-rate check | 1-3 min CPU | pre-training, pre-push |
| Alignment/text-audio corruption | ASR back-transcription CER on ≥20 sampled pairs per shard | 3-10 min CPU, once per shard | pre-training (shard acceptance) |
| Pairing scramble inside pipeline | Overfit-one-batch with *text-swapped-during-test* variant: fit 8 pairs, then assert swapping texts changes loss/outputs | 5-10 min MPS | pre-push (pilot tier) |
| Voice-prompt leakage (model repeats prompt, ignores text) | Text-swap metamorphic probe: fixed voice × {A,B} texts → outputs differ + ASR matches intended | ~3 min per checkpoint, CPU | post-training, pre-harvest; also in-run at step 500 |
| Conditioning destruction (es incident: fluent wrong-content Spanish) | Prose probe: fixed 10-sentence set → dual-ASR WER ceiling vs intended text | ~3 min, CPU | post-training, pre-harvest (THE missing gate) |
| Training collapse / babble | Whisper transcription of in-run ear-check at step ~500 (check_train_samples.py logic at step scope, not just harvest) | ~2 min, CPU, mid-run | in-run |
| Optimizer/loss wiring bugs | Initial-loss sanity + overfit-one-batch + grad-flow probe | 5-15 min MPS | pre-push |
| Silent nan/inf | Loss/grad isfinite assert every K steps (cheap, in-loop) | ~0 | in-run |

## Recommended gate lattice for tiny-tts (ordered by cost; new items marked NEW)

1. **pre-push / CI (seconds–minutes, CPU)** — existing pytest smoke suite; NEW: manifest linter
   (schema/counts/decodability) as `ops/lint_manifest.py` with exit codes; NEW: golden initial-loss
   pin for the pilot's tiny backend (we snapshot RNG already; pin the value).
2. **pre-training (1-15 min, MPS/CPU)** — existing `ensure_mimi_encoder` + latent-variance
   preflight; NEW: tensor-hash provenance audit of any weights twin; NEW: ASR back-transcription
   sampling per shard (fold into shardprep acceptance); NEW: overfit-one-batch tier in the pilot
   (`--smoke overfit-batch` running 8 samples × N steps, asserting final loss < threshold and
   grad-flow over all trainable param groups) **plus the text-swap assertion** so the test isn't
   satisfiable by text-ignoring memorization.
3. **in-run (~0 marginal)** — existing ear-check samples; NEW: isfinite assert on loss/grads every
   K steps; NEW: run the step-500 transcription lane (the check_train_samples.py collector already
   handles cadence dirs — invoke it in-run or immediately at first cadence checkpoint; exit-code
   abort so we kill void runs at step 500 instead of step 3000).
4. **post-training, pre-harvest (3 min, CPU)** — NEW: `ops/probe_conditioning.py`: fixed voice ×
   fixed 10-sentence set → synthesize → dual-ASR WER ceiling + pairwise output-difference assert.
   This is the single highest-value addition: it is the test that catches the es incident locally.
   Sits between "weights exist" and "push to Kaggle harvest" in the remote-venue flow.
5. **harvest (existing)** — check_train_samples.py over the full samples tree; eval readout with
   pre-registered expectations; dual-ASR control.

**Adopt vs copy**: adopt nothing heavyweight (no GE/pandera/whylogs/deepchecks — tabular, wrong
unit; no MFA/NeMo SDP — right ideas, wrong weight for a gate). Copy: manifest-lint operations
(NeMo), ASR back-transcription as the alignment oracle (WhisperX-style but whisper-only),
Karpathy overfit-batch with our text-swap amendment, metamorphic relations 1-4 as
`ops/probe_conditioning.py`. Every new item is a script with exit codes, runnable on the Mac and
inside Kaggle bootstrap identically.

## Citations

- Karpathy, A Recipe for Training Neural Networks, karpathy.github.io/2019/04/25/recipe/.
- Humbatova et al., Taxonomy of Real Faults in Deep Learning Systems, arXiv:2010.12567.
- Xie et al., Testing and Validating ML Classifiers by Metamorphic Testing (2011), PMC3082144.
- MTAM: Metamorphic Testing for Audio Content Moderation, arXiv:2509.24215.
- Zhang et al., Machine Learning Testing: Survey, Landscapes and Horizons (2022), IEEE TSE / arXiv:1906.10742.
- NVIDIA NeMo Framework docs: TTS dataset manifest conventions (24.12 user guide).
- Montreal Forced Aligner and the state of speech-to-text alignment in 2026, arXiv:2606.18466.
- Repo practice: idiap/coqui-ai-TTS tests/, espnet egs CI, mlx-examples smoke scripts (github.com).
