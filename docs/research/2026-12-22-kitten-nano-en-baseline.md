# Kitten TTS 2 Nano, English hard-text baseline

2026-12-22. Baseline-matrix model after piper and kitten-pico. Run id `20261222T100914Z-kitten-nano-9b1a0c16`, evidence in `eval/runs/20261222T100914Z-kitten-nano-9b1a0c16/` (run.json, manifest.jsonl, summary.json, 20 wavs), 38 rows appended to `eval/db/results.jsonl` by the harness.

## What ran

- Synthesizer: `KittenML/kitten-tts-2-nano` at revision `0843ae614780b04e4260c91b601e374c4b81250d`, ONNX int8 English graph `kitten_tts_2_nano_en.onnx` (17,364,795 bytes, artifact_bytes in the db), `voices_en.npz` (5.2 MB, 10 English voices, default Eleanor), same `g2p/` bundle as pico (CMUdict lexicon + BART fallback). English-only footprint about 29 MB in the HF cache.
- Runtime identical to the pico run: `kittenml` 0.9.9 `--no-deps` plus the curated minimal set (onnxruntime, misaki, num2words, soundfile, spacy + en_core_web_sm, torch + transformers for the BART G2P). Same unmodified upstream front end and chunking.
- ASR, suite and normalization identical to the piper run.

## Results

`wer/faster-whisper-small` mean 0.1266, max 0.7273, n=20 — marginally better than pico (0.1306) and piper (0.1638). Mean synthesis wall 0.49 s per utterance, mean audio 8.29 s, mean RTF 0.0648 (about 15x realtime).

Worst categories: emails 0.727, urls 0.583, phones 0.364, names 0.256. Clean: currency, homographs, ordinals, punctuation, codemix, longform (0.011); numbers 0.033, dates 0.036, abbreviations 0.077.

## Defects observed

Same failure classes as pico, with small differences:

1. URLs and emails still dropped by the G2P (identical WER 0.583 / 0.727).
2. Names slightly better than pico (0.256 vs 0.306) but still weak: "Saoirse Ronan" -> "Sours Ronan", "Chiwetel Ejiofor" -> "Chiwetel EGO4"-class errors; "Zelensky/Katarzyna/Reykjavik" row is clean.
3. Phones worse than pico (0.364 vs 0.273).
4. Longform clean (0.021 max), same as pico; no paragraph degradation observed.
5. "in one decade" -> "inches one decade" slip repeats on numbers-003, suggesting a shared front-end quirk rather than a pico-specific one.

## License

Apache-2.0 per the model card (models, voice packs, bundled G2P), same terms as pico. Register row added under "Eval baseline synthesizers".
