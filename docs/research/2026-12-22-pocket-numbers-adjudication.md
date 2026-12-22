# Adjudication: pocket en-numbers-003 is a real synthesis defect

Date: 2026-12-22. Question left open by `2026-12-22-asr-divergence-analysis.md`: on pocket en-numbers-003 whisper-small scores 0.000 while qwen-0.6b scores 0.78. Is qwen catching a synthesis defect whisper missed, or is qwen making a decoder slip? Verdict: real synthesis defect, and whisper-small's perfect score is a hallucinated reference-shaped transcript.

## Evidence

Reference: "The population grew from 2,403,118 to 2,511,006 in one decade."

- qwen-0.6b and qwen-1.7b transcribe the audio **verbatim identically**: "two thousand four hundred three thousand one hundred eighteen ... two thousand five eleven thousand six". Correct readings would carry "two million four hundred three thousand ...". The word "million" is absent from both independent-capacity transcripts.
- Two ASR sizes of the same family agreeing verbatim on a wrong reading is consistent with a correct transcription of defective audio, not with independent decoder slips (which would differ).
- Systematic cross-check on en-numbers-002 ("Pi is approximately 3.14159, not 3.15149"): whisper-small reads "3.1459" and qwen reads "three point one four five nine" — both drop a digit from the first number **in different surface forms**, consistent with the synthesis actually skipping/mumbling the second "one". Independent digit slips would not concentrate on the same position.
- en-numbers-001 ("1,247 items at 38.5 units") shows no defect: whisper reads it exactly and qwen reads "one thousand two hundred forty-seven" — same digits, different surface format. That case is pure normalization formatting (v4 territory), which makes it a control: when synthesis is correct, the lanes agree modulo format.

## Why whisper-small scored 0.000

whisper-small does not transcribe large numbers literally; it pattern-completes them. Given acoustically plausible digit-ish audio, it emits the most likely formatted digit string, which for a hard-text suite designed around those digits is often the reference itself. This is the strongest evidence yet for the dual-lane gate design: a whisper-only lane would certify pocket as perfect on exactly the category where it is defective.

## Consequences

1. pocket-tts has a structural large-number reading defect: multi-million numbers lose group names ("million"), long digit strings lose digits. This is a model-weights behavior, not a frontend normalization issue: inspection of `transformers/models/pocket_tts/processing_pocket_tts.py` shows no digit-to-words normalization stage, so digit strings are tokenized and the reading is learned behavior baked into the weights.
2. This is the first concrete, verified quality finding of the baseline matrix: the tiny-model market gap is not just licensing. The leading permissive-ish tiny model misreads large numbers — a category any navigation/finance/assistant use case hits constantly.
3. For our own model: number rendering must be a designed behavior (frontend normalization to words before the acoustic model, or explicit digit-reading training data), and the hard-text suite's numbers category is validated as discriminating.
4. The v4 normalization work (in flight) must not paper over this: merging spelled-out digit runs is correct for format differences, but "two thousand four hundred three thousand one hundred eighteen" must never canonicalize to 2,403,118 — the missing "million" is a content error and must keep scoring as one. This constraint is now part of the v4 acceptance criteria.
