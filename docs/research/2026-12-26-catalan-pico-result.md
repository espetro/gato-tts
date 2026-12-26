# Catalan: first releasable checkpoint

Date: 2026-12-26. Model: Kitten TTS 2 Pico Spanish, fine-tuned for 9,000 steps on Common Voice 16.1 Catalan (CC0, 18 Central-accent speakers, 23.6 h). File: `ca-dec8.onnx`, 5,056,611 bytes. Packed with `ops/pico/release.py`.

## Scores

100 held-out Common Voice sentences, judged by Whisper large-v3-turbo through `ttseval`, one run per voice. The exported file was scored, not the training weights.

| Voice | word error rate |
|---|---|
| Human recordings of the same sentences | 17.3% |
| 5 MB file, `mixf` | 18.2% |
| 5 MB file, `mixm` | 20.0% |
| All-4-bit file, `mixf` | 22.5% |
| All-4-bit file, `mixm` | 21.3% |

On `mixf`, 22 sentences score worse than the human reading, 19 better and 59 the same, so 100 sentences cannot separate the two. On `mixm` it is 32 worse, 19 better and 49 the same, so the male voice is probably a little harder to understand. This says the words can be understood. It says nothing about how natural the voice sounds, which nobody has judged yet.

## Rounding damaged the model

Storing every weight in 4 bits, as Kitten's own release does, damaged the fine-tuned model. Keeping only the `decoder.` weights in 8 bits brings the female voice from 22.5% to 18.2% and the male voice from 21.3% to 20.0% on the same sentences, with the file still at 5 MB. `ops/pico/export.py` now does this by default.

## What it gets wrong

- Personal articles run into names: "na Gina" is heard as "Nagina", "na Cora" as "Nakora". This is the largest group among the worst sentences, although the recogniser may be part of it.
- Foreign names are read with Catalan rules: "Steamboat Springs", "Fownhope".
- Digits and abbreviations are not read at all. The packed script warns about digits.

## What carries over to other languages

- The averaged voices `mixf` and `mixm` are what ships. The exporter now makes them from any set of speakers whose names end in `f` or `m`.
- The model adds random noise on every run. Comparing two outputs needs a fixed seed (`onnxruntime.set_seed` before loading), and then the packed script matches the scored code to within 0.00003.
