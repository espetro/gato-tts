# Piper baseline, English hard-text suite: first harness measurement

2026-12-22. First end-to-end run of `eval/ttseval` against a real synthesizer and a real ASR backend. `eval/db` was empty before this; the run below is the first set of scored rows.

## What ran

- Synthesizer: piper 1.9.2 (`uv tool`, binary `piper`), voice `en_US-lessac-low` (ONNX, low quality, 16 kHz). Model file `~/.cache/tiny-tts/piper/en_US-lessac-low.onnx`, 63,201,294 bytes, from `rhasspy/piper-voices` at revision `97f2183611472245675bc257b5849a85ad0e853e`.
- ASR: faster-whisper `small` via the new `faster-whisper` backend in `eval/ttseval/asr/faster_whisper_asr.py`. Package `faster-whisper==1.2.1` (ctranslate2 4.9.4), model `Systran/faster-whisper-small` at revision `536b0662742c02347bc0e980a01041f333bce120`, CPU int8, beam size 5. Chosen over `openai-whisper` because the latter pulls torch; faster-whisper covers the same Whisper family on CPU within the 1 GB local download policy.
- Suite: `eval/ttseval/suites/hardtext-en.jsonl`, 20 utterances, 13 categories, suite sha256 `dcc97ae9...`.

## Commands

```bash
uv pip install -e '.[dev,faster-whisper]'          # adds faster-whisper backend deps
.venv/bin/pytest eval/tests -q                     # 9 passed
coordinate run -- .venv/bin/ttseval matrix \
  --synth "piper:$HOME/.cache/tiny-tts/piper/en_US-lessac-low.onnx" \
  --lang en --asr faster-whisper:small \
  --runtime piper-1.9.2 --hardware mac \
  --checkpoint "$HOME/.cache/tiny-tts/piper/en_US-lessac-low.onnx"
```

Run id `20261222T095947Z-piper-7ea1e7fd`. Evidence in `eval/runs/20261222T095947Z-piper-7ea1e7fd/` (run.json, manifest.jsonl, summary.json, 20 wavs). 38 rows appended to `eval/db/results.jsonl` by `ttseval.report.append_row` through `run_matrix`: 20 utterance rows, 4 performance benchmark rows, 1 language aggregate, 13 category aggregates.

## Results

Overall `wer/faster-whisper-small` mean 0.1638, max 0.7000, n=20.

| Category | Mean WER | Max WER | n |
|---|---|---|---|
| numbers | 0.0000 | 0.0000 | 3 |
| homographs | 0.0000 | 0.0000 | 2 |
| punctuation | 0.0000 | 0.0000 | 1 |
| longform | 0.0583 | 0.0625 | 2 |
| codemix | 0.1429 | 0.1429 | 1 |
| emails | 0.1818 | 0.1818 | 1 |
| abbreviations | 0.2527 | 0.4286 | 2 |
| dates | 0.2435 | 0.2727 | 2 |
| currency | 0.2500 | 0.2500 | 1 |
| phones | 0.2727 | 0.2727 | 1 |
| ordinals | 0.2857 | 0.2857 | 1 |
| urls | 0.3333 | 0.3333 | 1 |
| names | 0.3500 | 0.7000 | 2 |

Performance: mean total synthesis wall time 0.38 s per utterance, mean audio 8.06 s, mean RTF 0.059 (piper is roughly 17x realtime on this Mac for this voice). `ttfa` is not recorded for the piper adapter because it synthesizes a whole utterance to a wav file; the SynthResult field stays None and no `performance/ttfa` rows were written.

## Harness defects and caveats found

1. **New backend added.** `eval/ttseval/asr/` only had `whisper:` (openai-whisper, torch) and `qwen:` (remote GPU lane). Neither fits the local CPU policy, so `faster-whisper[:size]` was added as a third lane and registered in `asr/base.py`, with `faster-whisper>=1.1,<2` as a pyproject optional extra. This is a harness addition, not a fix; the harness itself ran correctly once the backend existed.
2. **ASR-side normalization inflates literal categories.** The scorer normalizes punctuation but does not invert spoken forms. Whisper writes "first" for "1st", "12 slash 25 slash 1999" for "12/25/1999", "$1099.99" for "$1,099.99", "9.45 a.m." for "9:45 AM". Several of the worst utterances are probably correct readings scored as errors. This is the dominant error source in numbers-adjacent categories and it will affect every model equally, but it means the absolute WER for dates, ordinals, urls, phones and currency overstates synthesis error. Whether to add hypothesis-side ITN is a normalization-version decision (AGENTS.md rule 4) and needs a migration note; not changed here.
3. **`piper` adapter needed no fixes.** `piper_adapter.py` worked as written. Minor note: it passes raw suite text to piper's stdin, so whatever piper's frontend does with URLs and emails is part of the measurement, which is what we want for a baseline.
4. **Qwen ASR lane untested.** `qwen_asr.py` remains unexecuted by design (remote GPU lane, out of scope).
5. Piper voice license is still unverified in `docs/provenance-register.md`; a `research-only` eval-baseline row was added alongside `Systran/faster-whisper-small`.

## What this number means

0.1638 mean WER is the floor any tiny-tts candidate must beat on this suite with this ASR lane, modulo the normalization caveat above. It is one voice, one language, one ASR family; treat it as a smoke-test-grade baseline until a second ASR lane (Qwen3-ASR on the remote worker) confirms it.
