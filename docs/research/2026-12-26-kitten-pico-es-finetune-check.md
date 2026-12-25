# Kitten TTS 2 pico: can we fine-tune it, and does it need espeak?

Checked 2026-12-26. Weights `KittenML/kitten-tts-2-pico` at a5632de, source `KittenML/KittenTTS` at 7dbd28f, both Apache-2.0. Files are in `/Volumes/KeVagiBe/agents/cache/tiny-tts/kitten`, scratch scripts and run evidence in `kitten-work` beside it.

## Findings

- 7.24M parameters per language, StyleTTS2-style, not autoregressive, IPA input. fp32 is 29.0 MB, int4 is 3.97 MB. A Spanish voice file with four fp32 voices adds 2.1 MB.
- espeak-ng is only the text-to-phoneme step for the non-English languages. It is not in the weights or the ONNX graph. `training/ipa.py` plus a few mapping rules (soft b/d/g, ŋ, ɛ before a nasal, one-symbol diphthongs) replaces it for Spanish.
- Gradients reach 549 of 553 tensors. The other four (BERT pooler, one source layer) are unused at inference.
- Not published: training code, style encoder, aligner, pitch extractor, discriminators. The release has fixed voices only, so a new voice needs its own style vectors.
- The release does not document its training data. Check that before shipping a derivative.

## Spanish WER

faster-whisper small, seed 1, voice Sofia. Plain n=40, hardtext n=14.

| Model | Phonemes | plain | hardtext |
|---|---|---|---|
| pico int4 | ours | 0.005 | 0.232 with our verbalizer |
| pico int4 | espeak | 0.015 | 0.221, espeak reads the numbers |
| pico fp32 | ours | 0.010 | not run |
| our w512 student, step 4,000 | plain text | 0.0235 | 0.408, no verbalizer |
| Kyutai teacher | plain text | 0.020 | 0.485, no verbalizer |

Plain differences between the Kitten rows are one or two sentences, so noise. The hardtext rows are not like for like: the student and teacher had no verbalizer. The phone number scores 1.38 partly because the ASR writes correct digits separately. WER says nothing about naturalness, and nobody has listened yet.

## Training test

160 CPU steps on 16 sentences, turning voice Sofia into Pablo with targets made by the same model. Held-out spectral distance (4 sentences) went from 0.796 to 0.482, against 0.044 for the same model with new noise, and flattened after about 120 steps. This shows that the loop trains. It does not show that real recordings improve the model.
