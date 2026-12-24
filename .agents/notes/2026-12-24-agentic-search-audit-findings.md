# Agentic architecture search + self-improvement audit: durable findings

Date: 2026-12-24. Full doc: `docs/research/2026-12-24-agentic-architecture-search-research-and-audit.md`.
Code: `training/searchratchet.py`. Machine-level canary: `_own/assay/scenarios/tiny-tts-qat-search-ratchet.json`.

## The audit finding that changes how we work

The self-improvement loop on this machine optimizes **measurement**, not the model.

Measured on 2026-12-24:

- `assay/.assay/ledger.jsonl` had 3 entries, all 2026-12-21, one scenario. `assay/iterations.jsonl`
  had 17 events, none since 2026-12-21. The substrate was idle three days.
- The tiny-tts eval data is `eval/db/results.jsonl` (5,679 rows) and `eval/runs/` (41 dirs).
  **`eval/db/ttseval.db` and `eval/db/ttseval.sqlite` are 0-byte placeholders** (gitignored via
  the global `*.db` / `*.sqlite` rule). Auditing "is the eval db populated" by file size gives
  the wrong answer. Look at `results.jsonl`.
- `coordinate` is alive (498 jobs, 12,884 events) but **bursty**: 43 jobs on 12-22, 36 on
  12-23, a gap after. The tts-watchdog ran hourly 12-23 12:15 to 19:27, then stopped.
- Mutation activity concentrated where it should: 8 distinct config variants for `pocket`/es
  (the hardest cell), 1 for most other model/language pairs. The loop is a hill-climb over a
  hard case.

So the loop exists and works, but it has **never run an architecture or weight search**. There
was no candidate pool, no keep/discard ledger, no frontier to resume. Retention was strong for
measurements and absent for the search.

Real gains so far are all in the harness: five versions of English normalization plus versioned
es/fr/de/ko normalizers, the verbalizer lane (`verb:pocket`), and the wasm quantization lanes.
The int4 wasm artifact measured **4,230,783 bytes vs 7,953,526** unquantized (46.8% smaller)
at RTF 0.0437 -> 0.1152. That is the shape of an achieved compression win.

## What we adopted, and why not the fancy version

**Adopted: the autoresearch shape** (karpathy/autoresearch `program.md`): one mutable file,
one frozen evaluator, a `keep`/`discard` ledger, a branch ratchet, a fixed per-experiment
budget so time is not a confound.

**Rejected: the self-modifying-agent shape** (DGM, Hyperagents, ADAS). The verified papers say
why. Hyperagents (arXiv 2603.19461) states that plain DGM-style loops rely on "fixed,
handcrafted meta-level mechanisms" and that the alignment between coding ability and
self-modification ability "does not generally hold beyond coding domains". We do not need a
self-modifying outer loop; we need a ratchet. ASI-Arch (1,773 experiments) and AutoResearch-RL
(~300 overnight iterations) also cost far more than one M4 Air affords, and we must run tens of
experiments, not thousands.

**Important caveat we verified by reading `program.md`**: the evaluator boundary in autoresearch
is a **written rule, not an enforced sandbox**. Copying the pattern means enforcing the boundary
mechanically, or the search agent can quietly move the goalposts. Ours is enforced by keeping
the evaluator in a separate module the candidate config cannot reach.

## The first search target, and what it must not become

**Search: the int4 keep-list.** The QAT spike measured it as the load-bearing decision
(quantizing the adaLN modulation path costs ~58% more held-out loss). Small discrete space,
machine-gradeable metric, already implemented, directly on the critical path to the 6M-byte
target.

**Do not search speech quality directly.** AlphaEvolve says it plainly: an automated metric
"puts tasks that require manual experimentation out of our scope". WER via ASR is noisy and
slow at this budget; naturalness is not available at all. `eval/ttseval` remains the only
source of quality claims (AGENTS.md rule 1). The relationship between the flow-head probe and
WER is **UNVERIFIABLE** today.

## The trap the pilot hit immediately

At the spike's full settings (400 steps, dim 512, depth 6, 3 seeds) the `body` scope beat the
`all` scope clearly. At smoke scale (40 steps, dim 256, depth 4, 1 seed) **the ordering
reversed**: `all` scored 1.849 vs `body` 1.949.

This is why the ratchet *measures* rather than assumes, and why the shipped pilot bakes in no
expectation about which scope wins. A search harness that hardcodes the known-good answer is
not a search harness.

Second trap: seed noise is +/-0.004 on a metric whose real differences were 0.01 to 0.08.
**Single-seed comparisons produce false verdicts.** Every candidate needs multiple seeds.

## The shape of the ratchet

`training/searchratchet.py`, two verbs:

- `score <candidate.json>`: mean and sd of held-out flow loss over N seeds. Exit 1 on divergence.
- `compare <candidate.json> --incumbent <score.json>`: `KEEP` only on a **strictly** lower
  mean with no divergence. A tie is DISCARD, so the ratchet does not accumulate noise.

It reads `training.qat_spike` rather than reimplementing quantization, keeping the fake-quant
grid byte-identical to `training/sizecheck.py`. It never writes a quality score.

## Order of operations that must not be reversed

1. Promote `FakeQuantLinear` to a reusable module with the **byte-for-byte packer parity test**
   against `training/sizecheck.py` (backlog 6b(a)). A fake-quant grid that differs from the
   packer optimizes the wrong noise.
2. Run the search at the spike's real settings with a ledger. ~40 s per candidate on MPS.
3. When the es proof checkpoint lands (backlog 7), measure the int4 **PTQ** tax end-to-end.
   **If PTQ is near-lossless, the whole QAT branch closes and no search is needed.** This check
   comes before the search, not after.
4. Append lineage to `_own/assay/iterations.jsonl` when the search produces its first `keep`.

## Do not conflate the parallel MPS probes

The QAT/PTQ probes running on this machine on 2026-12-24
(`/Volumes/Sandisk/agents/tmp/comilla-mps/probe-qat`, `probe-ptq`) belong to the **comilla**
VSR project: different model, different data, 8-bit `final-fraction` schedule. They are not
evidence about our flow head and must never be cited as such.
