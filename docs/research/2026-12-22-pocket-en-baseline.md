# Pocket TTS English, hard-text baseline

2026-12-22. Fifth and last baseline-matrix model, completing the M0 slice after piper, kitten-pico, kitten-nano and phonon. Pocket TTS matters doubly here: it is the quality bar and the architecture this project trains on, so these are also the first harness rows for "our own artifact". Run id `20261222T104540Z-pocket-bb76b2ac`, evidence in `eval/runs/20261222T104540Z-pocket-bb76b2ac/` (run.json, manifest.jsonl, summary.json, 20 wavs), 38 rows appended to `eval/db/results.jsonl` by the harness (20 utterance, 4 performance, 14 aggregate), 224 rows total in the db.

## What ran

- Synthesizer: Pocket TTS via the eval adapter `eval/ttseval/synth/pocket_adapter.py`, driving the pinned training fork (kyutai-labs/pocket-tts, MIT, commit `796abfa0037a4172e9334566b3cfbf6df8eec240`, checked out at `~/.cache/tiny-tts/pocket-tts-fork`) rather than the PyPI package, so the evaluated path is byte-identical to the training fork.
- Configuration, chosen to be the shipping default: language `english` (`pocket_tts/config/english.yaml`, the same weights as `english_2026-10`); all default generation parameters from the config (temperature 0.3, sampler_decode_steps 1, eos_threshold -4.0, fp32, CPU — `TTSModel` pins torch to one thread); voice `alba`, the fork's `DEFAULT_VOICE_FALLBACK`, i.e. the voice a bare `pocket-tts generate` speaks with. `load_model(language="english")` resolves weights through the config's `weights_path_without_voice_cloning` (`kyutai/pocket-tts-without-voice-cloning/languages/english/model.safetensors@a7056f505a4a8ca72d8b5fb1440071d6f1a35739`, 219,029,196 bytes) because the `kyutai/pocket-tts` repo is auth-gated; both repos carry the identical safetensors LFS object (verified by oid), and no voice cloning is exercised — alba is the released predefined embedding from the same non-gated repo. Total download 225.3 MB (weights + tokenizer.json + alba embedding), well inside the 1 GB budget.
- Timing semantics: model + voice state load once at adapter construction (12.5 s); per-utterance `seconds_total` is the wall clock of `generate_audio` only (steady-state generation, the voice state re-cloned per call via `copy_state=True`). RTF excludes model load, unlike the piper/phonon adapters whose per-utterance subprocess timing includes it. This makes pocket's RTF optimistic relative to those two and is called out in every row's provenance via the run config.
- ASR: faster-whisper `small` at revision `536b0662742c02347bc0e980a01041f333bce120`, identical to the other four runs. Normalization pinned to v2 on the CLI (`--normalization-version v2`) because v3 is mid-flight on another branch of work and must not contaminate cross-model comparability; the four existing baselines are all v2.
- Suite: `eval/ttseval/suites/hardtext-en.jsonl`, 20 utterances, 13 categories, suite sha256 `dcc97ae9...` (unchanged).

## Commands

```bash
.venv/bin/pytest eval/tests/test_pocket_adapter.py -q    # 5 passed
.venv/bin/ttseval matrix \
  --synth pocket \
  --lang en --asr faster-whisper:small \
  --runtime pocket-tts-796abfa0 --hardware mac \
  --checkpoint "kyutai/pocket-tts-without-voice-cloning/languages/english@a7056f505a4a8ca72d8b5fb1440071d6f1a35739" \
  --normalization-version v2
```

## Results

Overall `wer/faster-whisper-small` mean 0.0754, max 0.3636, n=20 — best of the five baselines (phonon 0.0798, kitten-nano 0.1266, kitten-pico 0.1306, piper 0.1638). Mean generation wall time 4.18 s per utterance, mean audio 7.45 s, mean RTF 0.572 (~1.7x realtime steady-state on this Mac, torch single-threaded CPU; the model card's ~6x figure is on an M4 and this machine was also running sibling eval workers). Footprint per row: 225,273,348 bytes (fp32 weights + tokenizer + voice embedding). No `ttfa` rows: `generate_audio` is whole-utterance, like the piper adapter.

| Category | Mean WER | Max WER | n |
|---|---|---|---|
| codemix | 0.0000 | 0.0000 | 1 |
| dates | 0.0000 | 0.0000 | 2 |
| homographs | 0.0000 | 0.0000 | 2 |
| ordinals | 0.0000 | 0.0000 | 1 |
| punctuation | 0.0000 | 0.0000 | 1 |
| longform | 0.0106 | 0.0213 | 2 |
| abbreviations | 0.0769 | 0.1538 | 2 |
| urls | 0.0833 | 0.0833 | 1 |
| numbers | 0.0833 | 0.2500 | 3 |
| currency | 0.1429 | 0.1429 | 1 |
| names | 0.1556 | 0.2000 | 2 |
| phones | 0.1818 | 0.1818 | 1 |
| emails | 0.3636 | 0.3636 | 1 |

Category means sorted cleanest-first.

Defects observed, worst first:

1. **Emails are the worst row** (0.364): "dr.martinez-lopez@research-institute.org" synthesizes as "dr. martinez lopez researchinstitute.org" — the local part is spoken as words (arguably a reasonable reading) and the hyphen in the domain is not voiced, so the domain collapses into a different string than the reference even after v2 normalization. Same texture as phonon's email row, same 0.364; the ASR-side normalization caveat from the piper report applies.
2. **Names** (0.156): "Saoirse Ronan" -> "Sauras, Ronan", "Chiwetel Ejiofor" -> "Chuitel-Ejiofor"; a function word also flips ("met" -> "and" in en-names-002). Better than both kittens and piper, worse than phonon (0.150), same dominant failure.
3. **Currency is spoken digit-by-digit** (0.143): "$1,099.99" -> "1099999" — whisper wrote digits, meaning the model voiced the amount as a digit string ("one zero nine nine nine nine dot nine nine" or similar) rather than an amount. The euros figure "1,023.40" came back as digits "1023.40" and scored clean only because v2 strips punctuation. Phonon read "$1,099.99" correctly ("$1099.99" hyp) for comparison; pocket's front end has no number normalization at all (raw suite text in, matching the piper adapter's contract).
4. **Sporadic digit slips** (numbers 0.083 mean, 0.25 max): "3.14159" -> "3.1459" and "3.15149" -> "3.149" in the same utterance — trailing digits dropped, one wrong. en-numbers-001 is clean, so not systematic.
5. **Phone extension drops a digit** (0.182): "+1 (415) 555-0132" -> "plus 1-415-555-0132" is actually the best grouping of all five models, but "extension 4407" -> "407". Phonon had the inverse problem (good extension, bad area-code grouping).
6. **Clean where it should be**: dates and ordinals 0.0 (piper 0.2435/0.2857, phonon 0.071 on dates), homographs and codemix clean, longform 0.011 mean with no degradation over 28 s of audio (max 0.021).

## Harness defects and caveats found

1. **New adapter only; harness untouched.** `matrix.py`, `score.py`, ASR backends all behaved. The adapter loads the model once and times steady-state generation, a deliberate semantic difference from the subprocess adapters — recorded here so RTF comparisons across models account for it (pocket's 0.572 excludes ~12.5 s one-time load; phonon's 0.0925 includes process spawn + load per utterance).
2. **Sampling is stochastic** (temperature 0.3): pocket rows are not bit-reproducible across runs, unlike phonon's deterministic default seed. A repeat run would move individual utterances by a word or two; the mean should be stable within a few points of WER.
3. **v2 normalization penalizes hyphenated compounds** in emails/urls ("research-institute" vs "researchinstitute" is a word error under v2). v3, mid-flight on the normalization worker, is documented to fix over-normalization bugs of exactly this kind — expect the email/url/currency rows to move under v3. That is why this run is pinned to v2: comparability with the four existing baselines beats newer-but-incomparable scoring.
4. **torch MPS not used**: ctranslate2 suggests an MPS backend for the ASR lane, and torch could run the synth on MPS too; both lanes stay CPU per the CPU-only policy, and pocket's own docs say Apple-Silicon GPU gives no speedup at batch size 1.
5. **Single-threaded synthesis** is the fork's own choice (`torch.set_num_threads(1)` in `TTSModel`, "uses only 2 CPU cores" per the model card); not an adapter cap.

## License and provenance status

Weights and the alba voice embedding are CC-BY 4.0 per the model-card metadata of `kyutai/pocket-tts-without-voice-cloning`; there is no standalone LICENSE file in the weights repo (verified 404), so the model card is the license text. Both rows are in `docs/provenance-register.md` as research-only, same constraint chain as the Mimi codec row: eval baseline allowed, shipping or teacher chain blocked until the codec audit resolves. The gated `kyutai/pocket-tts` repo carries the identical weights (same LFS oid) under a gated-use prompt (voice-impersonation and disinformation prohibitions); we never touched it — the run resolved everything from the non-gated repo.

## What this number means

0.0754 mean WER v2 makes Pocket TTS the strongest of the five M0 baselines on this suite, ahead of phonon-31m (0.0798) at roughly 3.5x the footprint (225 MB vs 62 MB) and ~6x the steady-state RTF (0.572 vs 0.0925). The gap to phonon is real but small, and both are dominated by the same three textures — emails, names, number readings — most of which sit in the ASR/normalization layer as much as in synthesis. As the architecture tiny-tts trains on, the pocket row is the reference its own checkpoints must beat, with the caveat that these are stochastic-sample numbers: a candidate claiming victory over 0.0754 needs margin, not a tie.
