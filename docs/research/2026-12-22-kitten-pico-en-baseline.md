# Kitten TTS 2 Pico, English hard-text baseline

2026-12-22. Second baseline-matrix model after piper. Run id `20261222T100832Z-kitten-pico-9b0bc42f`, evidence in `eval/runs/20261222T100832Z-kitten-pico-9b0bc42f/` (run.json, manifest.jsonl, summary.json, 20 wavs), 38 rows appended to `eval/db/results.jsonl` by the harness.

## What ran

- Synthesizer: `KittenML/kitten-tts-2-pico` at revision `a5632deac7d92f6178db814d933eba746a97f2dc`, ONNX int8 English graph `kitten_tts_2_pico_en.onnx` (7,953,526 bytes, artifact_bytes in the db), `voices_en.npz` (2.1 MB, default voice Eleanor), vocab + `g2p/` (CMUdict-derived lexicon 3.4 MB, 0.75M-param BART G2P 3.0 MB). English-only footprint about 16.5 MB in the HF cache; only the `en` files were fetched.
- Runtime: `kittenml` 0.9.9 installed with `--no-deps` plus a curated minimal set (`onnxruntime` 1.32, `misaki` 0.9.4, `num2words`, `soundfile`, `spacy` 3.8.21 + `en_core_web_sm` 3.8.0, `torch` 2.16 and `transformers` 5.27.1 for the BART G2P fallback). The full `kittenml` dependency list (torchaudio, diffusers, librosa, phonemizer, espeakng_loader, ...) is unnecessary for the tiny ONNX path and was deliberately not installed; the torch/transformers pair is only exercised by the OOV-word G2P fallback.
- Front end is upstream's, unmodified: tts_norm normalization, misaki lexicon, CMUdict, BART G2P, vocab filtering, sentence-boundary chunking at 350 phonemes with 0.15 s joins.
- ASR and suite identical to the piper run: `faster-whisper:small`, hardtext-en, normalization v2 (the version current at run time).

## Results

`wer/faster-whisper-small` mean 0.1306, max 0.7273, n=20. Mean synthesis wall 0.29 s per utterance, mean audio 7.50 s, mean RTF 0.0437 (about 23x realtime; first-call frontend/ORT init is amortized over the run).

Worst categories: emails 0.727, urls 0.583, names 0.306, phones 0.273. Best: currency, homographs, ordinals, punctuation, longform all 0.000-0.011; numbers 0.033, dates 0.036, abbreviations 0.077.

## Defects observed

1. **URLs and email addresses are dropped, not spelled.** The English G2P reports them as unsayable and the frontend skips them: "Download it from https://example.com/files/report-2026.pdf" is spoken as "Download it from link before Friday" (WER 0.583), and the email becomes "Write to email address for the dataset" (WER 0.727). This is the dominant error source and it is a front-end coverage gap, not an acoustic one.
2. **Names are mangled by the fallback chain.** "Saoirse" -> "Sours", "Chiwetel" -> "Chiwetil", "Nguyen's" -> "Nuyen's", "Ejiofor" -> "Ejio 4" (WER 0.500 on names-001). The BART G2P guesses poorly on names, which upstream documents as expected; CMUdict covers only part of them.
3. **Phone extensions get re-segmented.** "+1 (415) 555-0132 or extension 4407" -> "plus 1-415-555-0132 or extension 4000-407" (WER 0.273).
4. **Longform is clean.** Both longform rows score 0.000 and 0.021; the HN-documented long-paragraph degradation did not appear on this suite. Chunking is sentence-level, so degradation would need longer single sentences to trigger.
5. Numbers are strong except one slip: "in one decade" -> "inches one decade" on numbers-003.

## License

Apache-2.0 per the model card, covering the ONNX weights, voice packs and bundled G2P files; repo code Apache-2.0. Register row added under "Eval baseline synthesizers". Note the flagship `KittenML/kitten-tts-2` (1.7B) is under the Stellon Labs Community License, not Apache-2.0; pico/nano/mini cards are Apache-2.0 and are the ones used here.
