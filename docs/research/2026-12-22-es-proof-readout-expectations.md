# Pre-registered expectations: es/fr proof-training readout

Written 2026-12-22 23:43 CET, BEFORE the es v4 harvest and readout. Purpose: prevent post-hoc rationalization. The readout compares the trained pocket-es model against stock pocket and the incumbent matrix, all at normalization v5.

## What the training run established (pre-readout facts)

- es v2/v3 partial runs: loss 1.6 -> -0.07 over 500 steps, healthy descent, median 1.09 s/step batch 8xaccum8 fp16, 8.7GB peak VRAM
- es v4: 320 clips (~0.9h MLS Spanish), 2500-3000 steps, donor spanish.yaml warm start

## Predictions (commit before seeing numbers)

1. **Prose categories improve materially vs stock pocket.** Stock pocket-es is an English-donor model reading Spanish; fine-tuning on real Spanish speech should fix prosody/phonotactics. Predicted: prose-ish categories drop visibly. Quantitative guess: 30-50% relative WER reduction on non-number categories.
2. **Numbers/phones/dates stay broken or nearly so.** MLS transcripts contain zero digit tokens (all spelled out in text but the eval references use digit forms; more importantly the training corpus has no spoken-numeral density). This is the documented number-void — fine-tuning cannot fix it. Predicted: numbers category WER stays within noise of stock, i.e. trained-es numbers >> 0.3.
3. **Trained-es overall mean lands between stock pocket and kitten-nano, probably closer to stock.** Beating kitten-nano es 0.133 (v5) on the FIRST proof run would be surprising; the proof validates the pipeline, not the ceiling. Scale-up (24h vs 0.9h) is where the real movement should come.
4. **Failure tells**: if prose does NOT improve, suspect (a) alignment corruption (bad boundaries), (b) lr too low/few steps, (c) the donor was already Spanish-capable and stock pocket-es is better than assumed. If EVERYTHING improves including numbers, suspect eval contamination — investigate before celebrating.
5. **fr mirrors es** with a lag; differences between them are informative about corpus quality rather than method.

## Decision consequences pre-committed

- Prose improves + numbers broken as predicted -> scale-up pushes justified (subject to explicit user confirmation); the numbers fix is the verbalizing frontend lane, not more data.
- No prose improvement -> do NOT scale up; the pipeline has a training-dynamics defect that 25x data will only amplify. Investigate first.
- Numbers mysteriously fixed -> investigate eval integrity before any decision.

## OUTCOME (2026-12-23 00:35): readout void — training input poisoned, not a model verdict

The first readout (0.99/1.0 both lanes) traced to void training: zeroed mimi encoder in the without-voice-cloning weights twin produced all-zero latents (docs/research/2026-12-23-void-training-incident.md). The predictions above remain UNTESTED — es v5 (fixed) is now running and the readout against these same expectations is the real test. Notably the incident validated the framework's core discipline: anomalous results triggered investigation before any scale-up decision, and the scale-up pushes never happened.
