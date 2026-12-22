# Incident: void training from the voice-cloning-stripped weights twin (2026-12-23)

## What happened

es v4 proof training completed 3000/3000 steps with a healthy loss descent (1.597 -> -0.995) and the eval readout was catastrophic: WER 0.9919 (whisper-small) / 1.0000 (qwen3-asr-0.6b), every utterance babble. Root cause chain, fully validated:

1. The tokenless Kaggle weights path resolves `kyutai/pocket-tts-without-voice-cloning`, upstream's twin with all 42 `mimi.encoder*`/`mimi.encoder_transformer*` tensors zeroed (voice cloning stripped at release).
2. `builders.py:179` loads strict=True — zeros load silently. `checkpointing.py export_pocket_safetensors` dumps `mimi.state_dict()` verbatim.
3. Latent precompute (train_utils.py:177) encodes the training shards THROUGH the dead encoder — every target latent and every voice-prompt latent is zeros.
4. Training on zero targets is trivially learnable: loss descends, weights barely move (embed mean|diff| 2.5% of stock magnitude), output is babble, EOS never fires. Every observable in training looked healthy.

## Evidence trail

- Artifact audit: 42/214 tensors all-zero, exactly the encoder set; key layout otherwise identical to stock.
- Ear-check samples at every checkpoint (500-3000): dense non-speech, whisper hallucinating YouTube-caption phrases — visible in hindsight from step 500.
- Encoder transplant into the artifact did NOT rescue synthesis (0.9731/1.0000): the damage was in training, not export. The artifact is worthless; only the fix-forward matters.
- Control: stock Spanish weights through the same harness (post devin adapter change): WER 0.4760 — harness healthy, adapter change exonerated.

## Cost

~3 GPU-hours void (es v4 full 70min, fr v2 ~85min partial, de ~25min partial). Both in-flight void runs were deleted mid-flight once the mechanism was confirmed — the correct quota-conserving call.

## Fix and prevention (504d36a + reassemblies)

- `training/pocket.py ensure_mimi_encoder`: at model construction, an all-zero encoder is transplanted from the committed stock tensors (`training/assets/mimi_encoder.safetensors`, byte-identical across the four language releases, provenance sidecar committed); loud ForkError if still zero — never train on a dead codec silently.
- Regression pins: training/tests/test_mimi_encoder.py.
- es/fr re-pushed fixed (es v5, fr v1 fresh slug after delete); de queues next.

## Process lessons

1. **Healthy loss curves prove nothing about data validity.** A degenerate target distribution is trivially learnable. Future kernel preflights should include a data-validity smoke: encode one clip, assert latent variance nonzero, assert trained-model sample at step N is speech-like (whisper CER on in-run samples would have caught this at step 500).
2. **The byte-identical-twin provenance claim was wrong for exactly the 42 encoder tensors** — verify twin artifacts tensor-by-tensor, not by layout.
3. The ear-check samples were screaming from step 500 and nobody listened because no automated lane reads them. The eval readout script's step-0 transcription now exists; consider a cheap automated gate.
4. Dual-ASR control again paid for itself: lanes agreeing at catastrophic level isolated the audio, not the measurement, within minutes.
