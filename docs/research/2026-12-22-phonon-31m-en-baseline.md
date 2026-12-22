# Phonon 31m English, hard-text baseline

2026-12-22. Baseline-matrix model after piper, kitten-pico and kitten-nano; best score so far. Run id `20261222T101000Z-phonon-31m-9dfd0d02`, evidence in `eval/runs/20261222T101000Z-phonon-31m-9dfd0d02/` (run.json, manifest.jsonl, summary.json, 20 wavs), 38 rows appended to `eval/db/results.jsonl` by the harness.

## What ran

- Synthesizer: `gradium/phonon-31m-en` at revision `92741c5b07d085ff840e26fea8ce43110b87852f` (the revision the ptts 0.10.0 binary pins by default), weights `model.q8.gguf` (64,512,352 bytes, artifact_bytes in the db), bundled `default-voice.safetensors`, tokenizer, config. 62 MB in the HF cache.
- Runtime: upstream `ptts` v0.10.0 standalone Rust binary (`gradium-ai/xn-ptts` GitHub release, aarch64-apple-darwin tarball, 25.8 MB binary) cached at `~/.cache/tiny-tts/ptts/ptts-0.10.0-aarch64-apple-darwin/ptts`. The PyPI `ptts` package has no arm64 macOS wheel for 0.10.0 (x86_64 only), so the release binary is the lightest working path; it needs no Python deps at all. The adapter (`eval/ttseval/synth/phonon_adapter.py`) shells out per utterance exactly like the piper adapter.
- CLI flags used: `--lang en --quant q8 -o out.wav`, default voice, default seed (deterministic: repeat runs produce identical files), default `--rewrites default` normalization (numbers, currency, dates, urls, emails, abbreviations) which is the model's intended front end and stays on.
- ASR, suite and normalization identical to the piper run.

## Results

`wer/faster-whisper-small` mean 0.0798, max 0.3636, n=20 — less than half the piper baseline (0.1638). Mean wall time per utterance 0.65 s including process spawn and model load, mean audio 8.85 s, mean RTF 0.0925 (about 11x realtime end-to-end; the binary itself reports internal RTF ~0.03 once loaded).

Worst categories: phones 0.364, emails 0.364, names 0.150, dates 0.071. Clean or near-clean: urls 0.000, codemix, homographs, ordinals, punctuation, currency, longform (0.011); numbers 0.083, abbreviations 0.077.

## Defects observed

1. **Names remain the weakest category** (0.150): "Saoirse Ronan" -> "Sasswarsh, Ronan", "Chiwetel Ejiofor" -> "Chiwetel EGO4". Better than both kittens but far from clean.
2. **Digit-level number slips**: "Pi is approximately 3.14159" -> "P is approximately 3.1459" (dropped "i", wrong digit); numbers-003 is clean, so this is sporadic, not systematic.
3. **Phone grouping**: "+1 (415) 555-0132" -> "plus 1-4-1-15-555-0132" — the area code gets spelled as digits instead of read as a number (WER 0.364).
4. **Email is spoken, not spelled**: "dr.martinez-lopez@research-institute.org" -> "duo.Martinez-Lopez at research-institute.org" (WER 0.364). The URL row scores 0.000 only because normalization v2 strips the punctuation differences; the hypothesis literally speaks the URL string.
5. **Longform clean** (0.021 max), no degradation.

## License and provenance status

Weights Apache-2.0 per the model card; the `ptts` runtime is MIT OR Apache-2.0. The register keeps `gradium/phonon-31m-en` research-only pending the Mimi/Pocket TTS codec-chain audit: eval-baseline use is allowed, teacher or shipping-chain use is not. Pinned-revision and runtime rows were added 2026-12-22.
