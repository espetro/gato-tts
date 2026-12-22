# int8 ort-web divergence: root cause is ORT GEMM prepacking, not WASM

2026-12-22. Follow-up to `2026-12-22-m1-runtime-slice.md` defect 2 ("int8 graph
divergence under onnxruntime-web, cause unknown"). Cause found, reproduced at
tensor level, and a verified workaround for the stock reference side.

## Verdict

Category (c) leaning (a): a fundamental fp-sensitivity in the model, triggered
by a **graph-optimization/kernel-selection difference inside onnxruntime
itself**, not by anything WASM-specific.

- Stock onnxruntime 1.32 CPU enables GEMM **prepacking** by default
  (`session.disable_prepacking=0`). The prepacked kernels sum fp32 products in a
  different order than the unpacked path, which is the only path
  onnxruntime-web's WASM EP has.
- The perturbation propagates chaotically through the duration predictor's LSTM
  and flips `Round()` on pre-round duration logits that sit within ~5e-4 of a
  .5 boundary.
- One flipped duration unit shifts that phoneme chunk by 600 samples (25 ms).
  The waveform is then globally misaligned, which the log-mel L1 metric reads
  as catastrophic (0.2-0.8) while ASR/WER is untouched — consistent with the
  M1 observation that the ASR lane was blind to this divergence.
- With durations matched, stock-unpacked vs ort-web on the worst utterance
  scores mel L1 0.0678 against a stock-vs-stock floor of 0.0699: dead on the
  noise floor.

## Evidence chain

All runs: `en-homographs-002` chunk 0 (80 tokens, worst mel L1 0.7648), fp32
voice pack, speed 1.0, ort-web 1.31.1 WASM vs onnxruntime 1.32.0 CPU.

1. **Full-tensor bisection.** `runtime/parity/dump_model.py` builds an
   instrumented graph (every node output exposed; the single
   `RandomNormalLike` replaced by `Sub(X,X)` zeros so both runtimes see
   identical inputs). `dump_stock.py` / `runtime/web/dump_intermediates.mjs`
   dump all 3,879 intermediates; `compare_dumps.py` walks them in node order.
   Result: everything upstream of the vocoder is bit-comparable; the first and
   only root divergence is `/Sin` — `sin()` of an unwrapped phase argument
   reaching 172,500 rad, where a 3-ULP input difference (relL2 3e-8) becomes a
   0.04 rad output error. Real, but it only moves the waveform relL2 to ~3.8%;
   it does not explain the parity failure. (int4 shows the identical mechanism
   with the same magnitude.)

2. **Duration outputs differ.** Real (non-instrumented) model, same feeds:
   stock ORT `graph_optimization_level=all` gives `durations` sum 170,
   ort-web gives 169. Index 28: stock 7, web 6. The instrumented model gives
   169 on both sides because pinning every node as a graph output disables the
   responsible optimization — which is itself the clue.

3. **Optimization level is the switch.** Stock ORT with
   `ORT_DISABLE_ALL` gives 169, matching ort-web exactly. ort-web `all` ==
   ort-web `disabled` == stock `disabled`.

4. **Prepacking is the transform.** Stock ORT `all` +
   `session.disable_prepacking=1` gives the pre-round value 6.4995203 →
   duration 6, bit-comparable to ort-web (6.4995213). Stock `all` default gives
   6.5185690 → duration 7. The true value sits ~5e-4 below the .5 boundary;
   the prepacked GEMM path's different summation order, amplified through ~80
   LSTM steps, moves it 0.019 — across the boundary.

5. **Generalizes.** Real-model duration comparison on five utterances: every
   parity-bad one has exactly one index flipped ±1
   (longform-002 idx216 3v2, currency-001 idx75 2v3, numbers-003 idx125 1v2);
   good ones have zero diffs. int4 stock durations are bit-identical with and
   without prepacking (its duration-path GEMMs do not take the prepacked
   kernel), and its pre-round margins are ~160x larger (6.58 vs 6.4995).

6. **End-to-end fix verified.** `run_parity.py int8 --voice fp32 --noprepack`
   (new `noprepack` synthesizer spec suffix; `KittenSynth` pre-seeds
   kittenml's session cache with `session.disable_prepacking=1`): mel L1
   0.0501 mean / 0.0671 max vs floor 0.0501 / 0.0683, corr 0.9996 — all 20
   utterances at the noise floor. Result JSON:
   `runtime/parity/out/parity-int8-fp32.json` (overwritten by this run).

## Answers to the task's three categories

- (a) ort-web kernel bug to route around: **no**. ort-web faithfully reproduces
  stock ORT's non-prepacked numerics; there is nothing to work around in the
  graph. The unwrapped-phase `Sin` sensitivity is real but second-order.
- (b) quantization-format issue fixable by re-export: **no**. int8 and int4
  graphs are structurally identical here; int4 escapes because prepacking does
  not perturb its GEMMs and its logits have larger margins — luck of the
  weight values, not a format property we can re-export int8 into.
- (c) fundamental numerics limitation: **yes, precisely**. `round()` on a
  duration logit 5e-4 from .5 is ill-conditioned; any runtime that sums fp32
  differently can flip it. ort-web is on the "correct" side of that coin flip
  relative to stock-default.

## Implications

- **int4 shipping target: unaffected.** Verified bit-identical durations and
  parity at floor. No action.
- **int8 parity going forward**: compare against stock with prepacking
  disabled (`kitten:pico:int8:noprepack`), or accept that ~half of int8
  utterances will show a one-unit duration flip vs stock-default. The flips
  are 25 ms timing shifts — ASR-invisible, mel-metric-fatal.
- **If int8 ever ships**: the duration head needs margin (retrain/export with
  logit regularization away from .5) or durations should be computed in fp64 —
  graph surgery cannot fix a genuinely ambiguous value.
- The same prepacking divergence presumably affects any kitten int8 consumer
  comparing ORT-CPU-default vs ORT-web; worth noting upstream.

## Tooling added (all committed)

- `runtime/parity/dump_model.py` — instrumented graph (all intermediates,
  deterministic noise), `kitten_int8_dump.onnx` / `kitten_int4_dump.onnx`.
- `runtime/parity/dump_stock.py`, `runtime/parity/compare_dumps.py` — stock
  dump + node-ordered tensor bisection.
- `runtime/parity/dump_duration_model.py` — minimal duration-head
  instrumentation that keeps `all` optimizations live.
- `runtime/parity/run_real_stock.py` + `runtime/web/run_real.mjs` —
  real-model waveform/duration dump on fixed feeds (the duration comparison
  evidence).
- `runtime/web/dump_intermediates.mjs` — ort-web side of the tensor dumps.
- `KittenSynth(prepack=False)` + `noprepack` spec suffix in
  `eval/ttseval/synth/{base,kitten_adapter}.py`; `--noprepack` flag in
  `run_parity.py`.

Gotcha worth remembering: tensor names differing only by case (`a5`/`A5`)
collide on case-insensitive APFS — dump filenames are index-prefixed.
