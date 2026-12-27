# Which released model to start a new language from

Date: 2026-12-27. Status: Polish decided, Dutch, Indonesian and Greek open.

## Question

Every new language so far (Catalan, Basque, Galician) was fine-tuned from the Spanish Kitten TTS 2 Pico. That was habit, not a measured choice. Does a start from a closer language give a better model for the same training time?

## Test

Polish was trained twice for 1,000 steps on the same data, once from the Russian weights and once from the Spanish ones. Everything else was the same, including the synthetic Spanish mixed in. Both were exported to the 5 MB file and scored on the same 100 held-out sentences with Whisper large-v3-turbo.

| Start | Words wrong, female | Words wrong, male | Validation mel | Rhythm | Pitch |
|---|---|---|---|---|---|
| Russian | 8.5% | 6.0% | 0.814 | 0.500 | 2.784 |
| Spanish | 25.4% | 17.6% | 0.845 | 0.499 | 2.776 |

For comparison: human recordings 7.0%, Piper 2.9%.

Averaged over both voices, the Spanish start gets 14.3 points more wrong. Resampling the 100 sentences gives a 95% range of 10.8 to 17.7. One training run per start, so the spread between repeated runs is unknown.

## What follows

- Polish continues from Russian to 5,000 steps.
- The validation losses hid almost all of this: 4% apart in mel, level in rhythm and pitch, while the error rate differs by a factor of three. Compare starts by scoring the exported file, not by validation loss.
- Counting sounds does not predict it. 10.6% of the sounds in the Polish training text have an embedding the Russian weights never trained, against 10.1% for the Spanish ones.
- It is open whether Catalan, Basque and Galician would gain from another start. Their female voices are already within about 3 points of the human recordings, so there is less to win.

## Next

Released weights that never saw the language are being scored on the test sentences of Polish, Dutch, Indonesian and Greek. If that ranks Russian over Spanish for Polish, it is a cheap way to pick candidates. The final choice still comes from two 1,000-step runs.
