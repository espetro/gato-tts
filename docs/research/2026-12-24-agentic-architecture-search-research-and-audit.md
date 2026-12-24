# Agent-driven architecture/weight search for tiny-tts: research and self-improvement audit

Date: 2026-12-24. Scope: (1) what state-of-the-art work does on agent-driven selective
weight/architecture search, (2) an honest audit of whether this machine's existing
self-improving setup is actually running, at what cadence, and whether it produced
improvements, (3) a concrete recommendation for tiny-tts, and (4) a runnable pilot.

Every claim below is marked **verified** (read a primary source directly), **measured**
(read from our own artifacts on this machine), or **UNVERIFIABLE**. Numbers quoted from
papers are the papers' own numbers and were not reproduced here.

## 0. Bottom line

The self-improving loop on this machine is real but **bursty, not continuous**, and it has
never run an *architecture or weight* search. Its mutation activity is concentrated in the
eval harness (normalization, verbalizer, quantization variants), where it produced real,
measured improvements. The single highest-leverage move for tiny-tts is **not** a new
research idea; it is to give the existing loop a frozen evaluator and a keep/discard
ratchet over the int4 keep-list, which the QAT spike already identified as the load-bearing
decision.

The pilot implementing exactly that is committed alongside this document:
`training/searchratchet.py`, `training/tests/test_searchratchet.py`,
`docs/research/search/*.json`, and the assay scenario
`scenarios/tiny-tts-qat-search-ratchet.json` in `_own/assay`.

## 1. State of the art: agent-driven search over architecture and weights

### 1.1 The pattern that matters: frozen evaluator + ratchet

**karpathy/autoresearch** (`program.md`, read verbatim from the repo at `master`).
Verified from the primary file:

- One mutable file (`train.py`); one read-only file (`prepare.py`) that holds "the fixed
  evaluation, data loading, tokenizer, and training constants". The agent may not modify
  the evaluation harness, install packages, or add dependencies.
- Fixed 5-minute wall-clock training budget per experiment, so training time is not a
  confound. A run exceeding 10 minutes is killed and treated as a failure.
- Single scalar metric (`val_bpb`, minimized). VRAM is a soft constraint.
- A `results.tsv` ledger with columns `commit / val_bpb / memory_gb / status / description`
  where status is `keep`, `discard` or `crash`. The file is deliberately left untracked by git.
- The ratchet: if the metric improved, keep the commit and advance the branch; if equal or
  worse, `git reset` back. Rewinding is discouraged ("very very sparingly").
- "NEVER STOP": once the loop begins, the agent does not pause to ask the human whether to
  continue.
- A simplicity criterion as an explicit tiebreaker: a 0.001 improvement that adds 20 lines
  of hacky code is not worth it; the same improvement from deleting code is.

The transferable part, and the part we are adopting, is the **fixed evaluator plus the
ratchet**, not the training code. One important caveat we verified by reading the file:
**the evaluator boundary in autoresearch is a written rule, not an enforced sandbox**. The
`prepare.py` file is read-only by convention. Anyone copying this pattern must enforce the
boundary mechanically (a separate checkout, a protected path, or a permission boundary),
or the search agent can quietly move the goalposts. We enforce it by keeping the evaluator
in a separate module that the agent's config cannot reach.

**AlphaEvolve** (arXiv 2506.13131). Verified from the abstract and paper summary. An
evolutionary coding agent whose LLM proposes direct code changes to a program, scored by
user-supplied evaluator functions `h` mapping a solution to scalar metrics, with a
persistent program database. The paper states the limitation explicitly: the automated
evaluation metric "puts tasks that require manual experimentation out of our scope". That
is exactly our situation for speech quality, which is why our first search target must be a
**machine-gradeable** proxy (held-out flow loss), not WER.

**GEPA** (arXiv 2507.19457, ICLR 2026 proceedings version also read). Verified from the
paper PDF. Relevant design points for us:

- It evolves only prompts (`Π_Φ`); the underlying LLM weights `Θ_Φ` stay fixed. This is
  prompt optimization, not weight search, so it is adjacent rather than directly
  applicable.
- Reflective mutation: run a candidate on a minibatch, show a reflection LM the
  trajectory plus score plus textual feedback, and ask it to attribute the failure to
  specific modules and propose a revision. Acceptance is "if the score improves, add it to
  the pool".
- Pareto-frontier selection across candidates rather than a single incumbent.
- The paper reports GEPA raising mean CUDA kernel vector utilization on NPUEval from 4.25%
  to 30.52%, and the fraction of KernelBench tasks beating baseline PyTorch speed from
  close to 0% to over 20%. These are the paper's numbers on inference-time code search,
  not reproduced here.

The transferable part for tiny-tts is **textual feedback attached to a scalar score**, and
**Pareto selection over multiple axes** (quality vs bytes vs latency), which matters
because our real objective is multi-objective (WER + artifact bytes + RTF).

**Darwin Gödel Machine** (arXiv 2505.22954, v3 revised 2026-03-12). Verified from the
abstract. DGM maintains an *archive* of agents, samples one, mutates it with a foundation
model, and empirically validates each change on coding benchmarks. Reported: SWE-bench from
20.0% to 50.0%, Polyglot from 14.2% to 30.7%. The paper states safety precautions were used
(sandboxing, human oversight).

**Hyperagents / DGM-H** (arXiv 2603.19461, v2 revised 2026-11-01). Verified from the
abstract. Extends DGM so the *meta-level modification procedure is itself editable*, i.e.
the search also improves how it searches. The paper is explicit about the failure mode of
plain DGM-style loops: existing self-improvement relies on "fixed, handcrafted meta-level
mechanisms, fundamentally limiting how fast such systems can improve", and the DGM
alignment between coding ability and self-modification skill "does not generally hold
beyond coding domains". The transferable warning, and the one we take seriously: **the
outer loop (what gets selected, how it is evaluated) stays fixed.**

**ADAS / Meta Agent Search** (arXiv 2408.08435, v2). Verified from the abstract. Agents
defined in code, a meta-agent programming better agents over a growing archive. This is the
canonical statement that the *search space itself* can be part of the search, but it is
about agent architecture, not model architecture.

**SEAL** (arXiv 2506.10943, NeurIPS 2025). Verified from the paper. Self-edits are
generated by the model itself and applied as real parameter updates; the reward is the
downstream performance of the *updated* model. Two limitations matter for us. First,
catastrophic forgetting: the paper measures performance on earlier tasks declining as the
number of edits increases, so a ratchet that only measures the current task can silently
regress old ones. Second, cost: each self-edit evaluation requires finetuning and
evaluating an entire model, "approximately 30-45 seconds" per evaluation. For tiny-tts the
analogous risk is a keep-list search that improves the current checkpoint while
regressing an earlier language.

**ASI-Arch** (arXiv 2507.18074, v2, COLM 2026). Verified from the abstract. A
research/experiment/analyze/update closed loop for neural architecture search: 1,773
experiments, 105 SOTA architectures on linear attention. The transferable part is the
**role separation** (propose, run, analyze, update) and the persistent database.

**ASI-Evolve** (arXiv 2603.29640) and **AutoResearch-RL** (arXiv 2603.07300) were
gathered in an earlier pass of this research. We note them for completeness but did not
re-verify them from primary sources in this session, so their specific numbers are
**UNVERIFIABLE** here.

### 1.2 Selective weight search: pruning, sparsity and mixed precision as a search space

**AgenticPruner** (arXiv 2601.12272, submitted 2026-01-18). Verified from the abstract.
Three agents: a Profiling Agent that analyzes architecture and MAC distributions, a Master
Agent that orchestrates with divergence monitoring, and an Analysis Agent that learns
strategies from historical attempts. Reported: in-context learning raises the convergence
success rate from 48% to 71% versus grid search; ResNet-50 at 1.77G MACs reaches 77.04%
accuracy (+0.91% vs baseline); ConvNeXt-Small at 8.17G MACs yields 1.41x GPU and 1.07x CPU
speedup with 45% parameter reduction. Key structural insight for us: **the search is over
budget compliance under a hard constraint** (MACs), with accuracy as the measured
side-effect. That is a better fit for tiny-tts than unconstrained accuracy search, because
our binding constraint is artifact bytes.

**ProfilingAgent** (arXiv 2509.05584). Verified from the abstract. Profiling-guided
multi-agent compression: the agent reasons over static metrics (MACs, parameter counts) and
dynamic signals (latency, memory) to design architecture-specific structured pruning and
post-training dynamic quantization, with an iterative prune/evaluate/recommend loop.
Reported: quantization up to 74% memory savings with <0.5% accuracy loss, inference
speedups up to 1.74x, and about 1% accuracy drop on ImageNet-1K while gaining ~2% on
ViT-B/16 on smaller datasets.

**TAP** (arXiv 2512.07419, mixed-precision quantization via training-free LLM proxy
discovery). Verified from the abstract and paper body excerpt. An evolutionary search over
two coupled discrete spaces: a proxy space (natural-language reasoning trace plus
deterministic executable code) and a configuration space (per-layer bit-width assignments).
Notably **training-free** and explicitly excludes Hessians, gradients and raw
weight/activation tensors, using only black-box task feedback. Reported: TAP-C reaches
72.63% Top-1 on ResNet-18 in 0.42 GPU hours, beating EMQ (72.28%) and OMPQ (72.08%), and
76.72% on ResNet-50 in 0.43 GPU hours. The transferable idea is the **two-space
decomposition** (search the scorer *and* the configuration), and that a search can avoid
gradient-based signals entirely.

**FastForward Pruning** (arXiv 2511.18977) and **Mixed Sparsity Pruning** (arXiv
2503.11164) were gathered in an earlier pass. MSP's transferable idea is a
FIM-inspired layer-wise sensitivity used to *initialize* the population of an evolutionary
algorithm, i.e. cheap sensitivity analysis seeds a smarter search. Specific numbers are
**UNVERIFIABLE** in this session.

### 1.3 What the literature does NOT give us

Three gaps matter for tiny-tts specifically:

1. **No source searched the int4 keep-list of a small flow-matching speech model.** The
   closest analogues are mixed-precision NAS papers on ImageNet CNNs and ViTs (TAP,
   ProfilingAgent, AgenticPruner). Nothing in our verified set covers a diffusion/flow
   head with an adaLN modulation path at 4-bit weight precision. So the *search space* is
   ours to define; the *loop shape* is borrowed.
2. **Every source with a strong result uses a machine-gradeable scalar.** AlphaEvolve says
   so explicitly. Speech quality for tiny-tts is not machine-gradeable at the scale where
   this loop would run (WER via ASR is available but noisy and slow; naturalness is not
   available at all). Therefore a quality-driven search loop is **not yet available**, and
   any proposal to run one would violate AGENTS.md rule 1.
3. **All the strong architectures are orders of magnitude more expensive** than the ~5
   minutes/experiment budget we can afford on an M4 Air (ASI-Arch: 1,773 experiments;
   AutoResearch-RL: ~300 overnight iterations). Our loop must run in tens of experiments,
   not thousands. This is the single biggest constraint on what we can expect.

## 2. Audit: is the self-improving setup actually used?

This section reports what we measured on this machine on 2026-12-24.

### 2.1 Assay, the machine-wide eval substrate

Measured from `_own/assay`:

- `.assay/ledger.jsonl` contains **3 lines**, all dated **2026-12-21**, all for the same
  scenario `coordinate-audit`, all gate-pass.
- `scenarios/` contains exactly **one** file: `coordinate-audit.json` (677 bytes).
- `iterations.jsonl` contains **17 events, all dated 2026-12-21**, covering agent-eval,
  d1-2b-mcp, ttscout, eval-tooling and assay's own start plus first dogfood.
- There are **no events after 2026-12-21**. That is a three-day silence.

Read against `docs/EVOLUTION.md`, the open items are still all open: the SQLite derived
store (item 1), the agent-eval scorer adapter (item 2), d1-2b graders (item 3), pass@k
statistics (item 4), browser/MCP scenario batteries (item 5), qrels relevance (item 6), the
coordinate replay harness (item 7), the `optimize` verb (item 8) and multi-machine merge
(item 9). The participation section of that manual asks every session to write or extend a
scenario when it builds or changes a tool. Measured against that instruction, the loop ran
its first dogfood on 2026-12-21 and then stopped.

**Item 8 is the one that matters for this task**: the `optimize` verb, "the optimizer
socket: candidate generation loop where external brains (GEPA adapter first) propose config
mutations and assay executes/scores/records them", is explicitly gated on "a real
parameter-search problem with a stable eval". tiny-tts's int4 keep-list search is exactly
such a problem, and the QAT spike already established a stable probe metric for it. The
gate condition is now satisfiable, which it was not when the item was written.

### 2.2 The tiny-tts eval harness, where the real results live

Measured:

- `eval/db/ttseval.db` and `eval/db/ttseval.sqlite` are **0 bytes**. They are empty
  placeholders, ignored by the global gitignore rule `*.db` / `*.sqlite`. Anyone auditing
  "is the eval db populated" by file size would conclude wrongly that it was never run.
- The real results are in **`eval/db/results.jsonl`: 5,679 rows**, plus **41 run
  directories** under `eval/runs/`.
- Coverage: 12 synthesis models (`pocket`, `kitten-pico`, `kitten-nano`, `qwen3-tts-0.6b`,
  `qwen3-tts-1.7b`, `piper`, `phonon-31m`, `melotts`, `verb:pocket`, and three
  `kitten-pico-wasm-*` quantization variants), 5 languages (en, es, fr, de, ko), 3 ASR
  lanes (faster-whisper-small, qwen3-asr-0.6b, qwen3-asr-1.7b).
- Metrics: `wer/<asr>`, `cer/<asr>`, and `performance/{rtf,artifact_bytes,seconds_total,
  audio_seconds,ttfa}`.
- Timestamp range: 2026-12-22 to 2026-12-23. No eval run since 2026-12-23.
- The `performance/` rows already carry the compression objective we would want a search
  over. Measured examples: `kitten-pico` artifact 7,953,526 bytes at RTF 0.0437; the wasm
  int4 variant 4,230,783 bytes at RTF 0.1152; `kitten-pico-wasm-int8-vfp32` 4,491,903 bytes
  at RTF 0.1299; `pocket` 225,273,348 bytes at RTF 0.5724.

Mutation activity, measured as distinct config variants per (model, language) across the
run manifests: `pocket`/es has **8** variants, `kitten-pico`/en has 3, `piper`/es and
`melotts`/ko and `verb:pocket`/es have 2, and everything else has exactly 1. So a
mutation-and-keep loop **does** exist and it **does** concentrate on the hardest cell
(pocket/es), which is what a hill-climb over a hard case looks like.

### 2.3 Coordinate, the actual living scheduler

Measured:

- **498 jobs** and **12,884 events** total.
- States: 286 done, 173 failed, 35 timed_out, 2 dead, 1 queued, 1 running.
- **Alive right now** (events timestamped during this session).
- Jobs per day: 12-22: 43, 12-23: 36, 12-24: 12 so far, 12-17: 37, 12-15: 49, 12-14: 32,
  12-16: 15, 12-20: 5, 12-01: 2. The 12-03/12-12/12-13 gap is visible.

The daily pattern is a **2-3 day sprint, then a gap**, not a continuous loop. Concretely,
the tts-watchdog ran hourly through 12-23 12:15 to 19:27 and then stopped; nothing of
that kind ran overnight.

One caution from this audit: the QAT/PTQ probes running on this machine on 12-24
(`/Volumes/Sandisk/agents/tmp/comilla-mps/probe-qat`, `probe-ptq`) belong to the
**comilla** VSR project, not to tiny-tts. They use a different model, different data and a
different QAT schedule (`final-fraction`, 8-bit). They are not evidence about our flow
head and must not be cited as such.

### 2.4 Retention: what survives a run

Measured:

- **Durable**: `eval/db/results.jsonl` (5,679 rows) with per-utterance and aggregate
  metrics; `eval/runs/<run-id>/` with `run.json` (config, config hash, environment,
  suite hashes), `manifest.jsonl` and `summary.json`; the git history; `docs/decisions.md`;
  the AGENTS.md rule set; `.agents/notes/`.
- **Not durable**: there is **no keep/discard ratchet** over architecture or weights
  anywhere in the repo. There is no candidate pool, no mutation archive, no search
  frontier. `docs/autonomy-policy.md` permits eval-harness mutation "within a gate, at
  most 5 iterations per gate failure", but nothing records the *sequence* of mutations or
  which were kept, so the loop cannot be resumed or audited as a search.
- The lineage file for the machine is `assay/iterations.jsonl`, and it has not been touched
  since 2026-12-21.

### 2.5 Did the loop yield improvements?

Yes, but in the harness, not in the model:

- **Normalization versioning**: five versions of the English normalization plus
  versioned Spanish, French, German and Korean normalizers, each with its own test file
  (`test_normalize_v2.py` ... `test_normalize_v5.py`, `test_normalize_ko_v1.py`,
  `test_normalize_multilingual.py`). Normalization changes are versioned per AGENTS.md
  rule 4 precisely so that later comparisons are valid. This is a real, measured
  improvement loop with a discipline most projects lack.
- **The verbalizer path**: `verb:pocket` exists as a distinct model lane in the results
  ledger, measuring the number-verbalizing frontend against the same suites.
- **The quantization lane**: `kitten-pico-wasm-int4`, `kitten-pico-wasm-int4-vfp32`,
  `kitten-pico-wasm-int8-vfp32` were all run through the harness, producing the byte and
  RTF numbers quoted above. The int4 wasm artifact is **4,230,783 bytes vs 7,953,526** for
  the same model unquantized, a **46.8% byte reduction**, with RTF rising from 0.0437 to
  0.1152. That is the shape of an achieved compression win.

Not yet achieved, and this is the gap the recommendation closes:

- **No agent-discovered architecture or weight change.** Every architecture decision in
  the project so far was hand-designed or taken from a paper (the pocket-tts fork, the
  width-256 student shape, the QAT keep-list, the teacher-cache distillation shape). The
  loop that exists optimizes *measurement and instrumentation*; it does not optimize *the
  model*.

### 2.6 Honest verdict

The audit answer to "is the self-improving setup actually being used, at what retention and
frequency, and did it produce improvements" is:

- **Used**: yes, but only in the eval-harness dimension, and only in bursts of 2-3 days
  with multi-day gaps.
- **Retention**: strong for measurements (`results.jsonl`, `eval/runs/`, git), absent for
  the search itself (no candidate pool, no keep/discard ledger, no frontier).
- **Improvements**: real and measured in normalization, verbalization and wasm
  quantization; none yet in architecture or weights.
- **The loop is running against the wrong target.** The highest-leverage available search
  space in tiny-tts right now is a discrete, machine-gradeable one that we already know is
  load-bearing: which modules stay in full precision under int4 QAT.

## 3. Recommendation

### 3.1 The shape to adopt

Borrow the **autoresearch** shape, not the self-modifying-agent shape.

Rationale, grounded in the verified sources: every source with a strong result either
(a) has a machine-gradeable scalar and a fixed evaluator (autoresearch, AlphaEvolve, GEPA),
or (b) needs thousands of experiments and tens of thousands of GPU-hours (ASI-Arch,
AutoResearch-RL). We have one M4 Air, a thermal envelope, and a working probe metric. That
rules out (b) and points at (a). DGM and Hyperagents add a self-modifying outer loop
whose own paper warns that the outer loop must stay fixed and that the alignment between
task ability and self-modification ability does not transfer across domains. We do not need
a self-modifying outer loop; we need a ratchet.

Concretely, for tiny-tts:

1. **One mutable artifact**: a small JSON candidate file holding the search space. For the
   first search: the int4 keep-list scope plus the quantization and optimizer choices.
2. **One frozen evaluator**: a script the search agent may not edit. It owns the metric,
   the seeds and the verdict rule.
3. **One ledger**: a `results.tsv`-style file, untracked by git, with
   `commit / metric / status / description` where status is `keep`, `discard` or `crash`.
4. **The ratchet**: advance the branch on strict improvement, reset on equal or worse.
5. **A fixed budget per experiment** so the comparison is not confounded by time, exactly
   as autoresearch fixes the 5-minute training budget.
6. **Multiple seeds** for every candidate, because the spike showed seed noise of
   ±0.004 on a metric whose differences were 0.01 to 0.08. Single-seed comparisons would
   have produced false verdicts.

### 3.2 What to search first, and what NOT to search yet

Search first: the **int4 keep-list** (which module groups stay in fp). Reasons: the QAT
spike measured it as the load-bearing decision (quantizing the adaLN modulation path cost
about 58% more held-out loss); the search space is small and discrete; the metric is
machine-gradeable and already implemented; and it is directly on the critical path to the
6M-byte artifact target.

Do **not** search yet: speech quality directly. It is not machine-gradeable at this
budget, and `eval/ttseval` must remain the only source of quality claims (AGENTS.md rule
1). The relationship between the flow-head probe and WER is **UNVERIFIABLE** today. Once
the es proof checkpoint exists (backlog item 7), the int4 PTQ tax can be measured
end-to-end, and only then does a quality-bearing search become legitimate.

### 3.3 The honest limits of this recommendation

- The keep-list search optimizes a **proxy**. A candidate that wins on held-out flow loss
  may not win on WER, and we cannot currently measure that.
- The probe measures the **flow head only**. The backbone is untested, and a larger model
  quantizes more easily (Rybakov et al.), so the keep-list found at one width may not
  transfer to another.
- The measured direction of the `body` vs `all` arms **did not reproduce** at smoke scale
  (40 steps, dim 256, depth 4, 1 seed): there `all` scored 1.849 against `body`'s 1.949.
  At the spike's full settings (400 steps, dim 512, depth 6, 3 seeds) `body` won clearly.
  This is exactly why the ratchet measures rather than assumes, and why the pilot ships no
  baked-in expectation about which scope wins.

## 4. The pilot (committed)

### 4.1 What was built

- **`training/searchratchet.py`**: the frozen evaluator. Two verbs:
  - `score <candidate.json>` runs the candidate across seeds and prints the mean and
    standard deviation of held-out flow loss. Exit 1 if any seed diverged.
  - `compare <candidate.json> --incumbent <score.json>` prints
    `{"verdict": "KEEP"|"DISCARD", ...}`. KEEP requires a **strictly** lower mean loss
    and no divergence. A tie is DISCARD, which is the ratchet refusing to accumulate
    noise.
  - It never writes a quality score. It reads `training.qat_spike` rather than
    reimplementing quantization, so the fake-quant grid stays byte-identical to
    `training/sizecheck.py`.
- **`training/tests/test_searchratchet.py`**: 5 regression tests covering KEEP on strict
  improvement, DISCARD on tie, DISCARD on divergence even when the loss is lower, exit 1 on
  divergence in `score`, and exit 2 on a missing config.
- **`docs/research/search/qat-keeplist-incumbent.json`** and
  **`docs/research/search/qat-keeplist-candidate-all.json`**: the incumbent and one
  candidate.
- **`_own/assay/scenarios/tiny-tts-qat-search-ratchet.json`**: the machine-level canary.
  It runs the ratchet through the **compiled assay binary** and asserts the verdict
  machinery actually executes.

### 4.2 Measured evidence

- Unit tests: **5 passed**.
- Direct run of `score`: `{"verb": "score", "scope": "body", "heldout_loss_mean":
  1.948813, ...}`, 6.2 s wall on MPS.
- Direct run of `compare` on a tie: verdict **DISCARD**, delta 0.0.
- Direct run of `compare` on a strict improvement: verdict **KEEP**.
- Through the compiled assay binary:
  `run tiny-tts-qat-search-ratchet-2026-12-24T11-43-31-352Z`, 1/1 trial pass, mean
  7361 ms, **gate: pass**, evidence under
  `_own/assay/.assay/runs/tiny-tts-qat-search-ratchet-2026-12-24T11-43-31-352Z/`.
  This is the first non-`coordinate-audit` scenario and the first ledger entry since
  2026-12-21 in that repo.

The artifact-is-the-product rule is satisfied: the gate was driven by the compiled
`bin/assay` binary, not by the TypeScript build.

### 4.3 What the pilot does NOT establish

- It is a **canary**, not a search. One scenario run proves the machinery executes and
  judges; it does not prove the search improves anything.
- The measured loss values in the pilot come from a 40-step, dim-256, depth-4 synthetic
  probe. They are not comparable to the spike's 400-step, dim-512 numbers and must not be
  quoted as such.
- No candidate has been kept. The ledger has one green canary, not a search trajectory.

### 4.4 The next step, concretely

1. Promote the spike's `FakeQuantLinear` into a reusable module with the byte-for-byte
   packer parity test against `training/sizecheck.py` (backlog item 6b(a)). This must land
   before any search run, because a fake-quant grid that differs from the packer optimizes
   the wrong noise.
2. Run the search on the keep-list with the spike's real settings (400 steps, dim 512,
   depth 6, **3 seeds**) and a ledger. Budget tens of candidates, not thousands: at ~40 s
   per candidate on MPS that is minutes per candidate and hours per frontier, which fits
   the machine.
3. When the es proof checkpoint lands (backlog item 7), measure the int4 PTQ tax
   end-to-end. If PTQ is near-lossless, the whole QAT branch closes and no search is
   needed. That check comes **before** the search, not after.
4. Append lineage to `_own/assay/iterations.jsonl` when the search produces its first
   `keep`.

## 5. Sources

Primary sources, read directly in this session:

- karpathy/autoresearch, `program.md` (repo at `master`).
- AlphaEvolve, arXiv 2506.13131.
- GEPA, arXiv 2507.19457 and the ICLR 2026 proceedings PDF.
- Darwin Godel Machine, arXiv 2505.22954 (v3).
- Hyperagents, arXiv 2603.19461 (v2).
- ADAS / Meta Agent Search, arXiv 2408.08435 (v2).
- SEAL, arXiv 2506.10943 and the NeurIPS 2025 proceedings PDF.
- ASI-Arch, arXiv 2507.18074 (v2, COLM 2026).
- AgenticPruner, arXiv 2601.12272.
- ProfilingAgent, arXiv 2509.05584.
- TAP (training-free mixed-precision proxy discovery), arXiv 2512.07419.

Gathered earlier in this research but **not re-verified from primary sources in this
session**, so their numbers are UNVERIFIABLE here: ASI-Evolve (arXiv 2603.29640),
AutoResearch-RL (arXiv 2603.07300), SEKI (arXiv 2502.20422), DeepEvolve (arXiv
2510.06056), FastForward Pruning (arXiv 2511.18977), Mixed Sparsity Pruning (arXiv
2503.11164).

Local evidence:

- `_own/assay/.assay/ledger.jsonl`, `_own/assay/iterations.jsonl`,
  `_own/assay/scenarios/`, `_own/assay/docs/EVOLUTION.md`, `_own/assay/docs/CONTRACTS.md`.
- `eval/db/results.jsonl`, `eval/runs/*/run.json` in this repo.
- `coordinate jobs --json`, `coordinate stats`, `coordinate events`.
- `docs/research/2026-12-24-qat-from-scratch-spike-results.md` and
  `docs/research/spike/qat-gate2-mps-s{0,1,2}.json` in this repo.
