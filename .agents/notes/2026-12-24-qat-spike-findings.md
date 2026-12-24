# QAT-from-scratch spike: durable findings

Date: 2026-12-24. Full results: `docs/research/2026-12-24-qat-from-scratch-spike-results.md`.
Code: `training/qat_spike.py`. Cross-project procedure: skill `qat-spike` in `~/.agents/skills/`.

## The finding that changes a decision

Quantization scope, not training schedule, determines whether int4 training works.

- int4 fake-quant from step 0 (held-out 0.1369 +/- 0.0045) matches int4 after a 20% fp warmup
  (0.1494 +/- 0.0041) within seed noise. **No warmup phase is needed.** The earlier
  literature-based recommendation of "warm up, then switch" was wrong for this model and is
  now withdrawn.
- Quantizing the adaLN modulation path as well costs ~58% more held-out loss
  (0.2160 +/- 0.0006 vs 0.1369), regardless of schedule. **Protect it.**
- TerDiT's RMSNorm remedy did not rescue the un-protected arm (0.2160 -> 0.2122, within noise)
  and made activation RMS worse. The TerDiT mechanism does not transfer to our flow head.
- Muon under fake-quant is stable (update norms 2.607 -> 2.662) and beats AdamW under int4
  (held-out 0.141 vs 0.232). Keep Muon.

## The keep-list to use

Full precision: input projection, final output head, adaLN modulation path.
Quantized: the transformer and MLP bodies.

This is the BitTTS-style "protect the front-ends" pattern, extended to protect the
conditioning path. It is a precision-allocation decision, not a schedule decision.

## Caveats that bound the finding

Flow head only (the backbone is untested), synthetic deterministic teacher (no text, voice or
mimi latent geometry), one width (512) and one bit format, loss not quality. Rybakov et al.
found larger models quantize more easily, so a 6M shipping target may be more fragile than
what was measured here.

## Gate still open

No trained width-256 int4 checkpoint exists yet, so the actual PTQ tax is unmeasured. If int4
PTQ on a real checkpoint is near-lossless, the whole QAT question closes regardless of this
spike. The packed-int4 path today is a byte-accounting formula (`training/sizecheck.py`) plus
a random-init byte proof; the fork's only real quantizer is int8 dynamic PTQ
(`pocket_tts/quantization.py`).

## Methodology traps found (all three bit us, all three are now regression-tested)

1. The warmup switch was a silent no-op: replacing modules to enable quantization skipped
   already-replaced modules, so both arms were int4 from step 0 and reported identical curves.
2. The quantizer cloned weights, consuming RNG and giving each arm a different initialization.
3. The first probe used a fixed batch, making it a memorization task rather than a learning one.

Arm parity is now asserted by construction: the warmup arm's loss is bit-identical to fp
before the switch, and the scratch arm differs at step 0.
