# How the voices are made

We don't train from scratch. Each voice starts from [Kitten TTS 2 Pico](https://huggingface.co/KittenML/kitten-tts-2-pico), a 7.24M parameter model in the StyleTTS 2 family with Apache-2.0 weights for eight languages, and learns a new language from 14 to 24 hours of openly licensed speech. The result is a 5 MB file.

No GPU cluster was involved. Catalan was trained on an Apple M4 and the rest mostly on an M1 with 8 GB of memory, at about 3.7 seconds per step. Catalan took 9,000 steps, Basque, Galician and Dutch 5,000, Polish 3,500. Polish started from the Russian model and Dutch from the German one.

The data side is in [data.md](data.md), the scores in [results.md](results.md). The code is in [`training/pico/`](../training/pico).

## Steps

```bash
cd training/pico && uv sync && cd ../..
alias py='uv run --project training/pico python'

py training/pico/setup.py                                # base weights, about 260 MB
py training/pico/cv_fetch.py DATASET data/ca/pack --speakers speakers.json --exclude test.jsonl
py training/pico/audio_stats.py data/ca/pack             # noise, bandwidth, trim points
py training/pico/prepare.py ca data/ca/pack data/ca/set --vocab models/kitten/pico/vocab.json --exclude test.jsonl
py training/pico/holdout.py data/ca/set test.jsonl --write
py training/pico/replay.py es spanish.jsonl data/es/replay   # speech by the base model
py training/pico/align.py data/ca/set data/es/replay     # when is each phoneme spoken?
py training/pico/train.py ca data/ca/set data/es/replay runs/ca --steps 9000
py training/pico/blend.py runs/ca/ema.safetensors out/ca.onnx --share 0.6   # mix with Kitten's decoder and export
py training/pico/score.py ca test.jsonl eval/ca eval/ca/recordings out/ca.onnx:mixf out/ca.onnx:mixm
py training/pico/natural.py eval/ca/recordings eval/ca/ca-mixf   # needs setup.py --mos
```

`cv_fetch.py` reads parquet sets. Use `tar_fetch.py` for Common Voice archives, `zip_fetch.py` for zips on a web server, `archive_fetch.py` for a corpus with one speaker, and `book_cut.py` for audiobooks. Each script explains its options at the top.

A new language also needs a converter from text to phonemes. Add `training/ipa_LANG.py` next to the others and list it in `training/pico/phonemes.py`.

## What training does

Each batch of 16 holds 12 real sentences and 4 that the base model spoke in Spanish. Those four keep the network from forgetting how to speak clearly. Every step trains three things:

- the part that predicts length, pitch and loudness, on whole sentences,
- the decoder that makes the sound, on stretches of 1.6 seconds,
- one style vector per speaker.

From step 4,000 on, two small critics also judge the sound. They start from zero, so they come late and help little.

## What we learned

**Start from the closest language.** Polish got two to three times fewer words wrong after 1,000 steps when it started from Kitten's Russian weights instead of the Spanish ones: 8.5% and 6.0% against 25.4% and 17.6%. The validation loss barely showed it, with 4% between them. Score the exported file and don't trust the loss. We ran each start once.

**Fine-tuning damages the sound, and averaging repairs it.** Our first voices were understandable but robotic. Swapping parts between our model and Kitten's showed why. Training mostly on spectrogram distance had blurred the decoder, while the loss kept improving. Because our decoder began as Kitten's, the two can be averaged weight by weight. With 60 to 70% Kitten the blur is mostly gone and the pronunciation stays. It needs no training and adds no size.

| Catalan, 30 sentences, female / male | Predicted rating (1 to 5) | Words wrong |
|---|---|---|
| Human recordings | 2.52 | 15.1% |
| First release | 1.44 / 1.26 | 16.3% / 18.8% |
| 50% Kitten | 2.36 / 2.42 | 14.7% / 17.1% |
| **60% Kitten, released** | **2.53 / 2.65** | **16.2% / 19.4%** |
| 70% Kitten | 2.67 / 2.79 | 19.1% / 19.6% |

**Half of a voice is its sound.** A voice is 256 numbers, 128 for the sound and 128 for rhythm and melody. Ours learned the second half well and the first half badly. The new voices take the sound from two of Kitten's speakers, averaged, and the rhythm from our own. That alone was worth about 0.5 points of predicted rating.

**The pitch tracker leaves holes in male voices.** It found no pitch in 14 to 27% of the vowel frames of several men. The decoder turns those frames into noise, which you hear as stutter. `train.py` now fills them.

**Round the decoder to 8 bits, the rest to 4.** With everything in 4 bits, the Catalan voices got 22.5% and 21.3% of the words wrong. With the decoder in 8 bits it was 18.2% and 20.0%, for 1.1 MB more.

## What didn't work

- **Training again with Kitten's decoder frozen.** No better than averaging in Galician (20.9% of words wrong, against 20.8% for just putting the original decoder back) and much worse in Polish (23.0% and 27.9%, against 5.4% and 4.4% for the longer run with averaging).
- **Adding a pretrained critic (BigVGAN v2).** It ran out of memory three times, then needed 18 seconds per step. We stopped before it could be judged, so this says nothing about whether critics help.
- **Denoising whole recordings.** It cost more detail in the speech than the noise did. See [data.md](data.md#from-recordings-to-a-training-set).

## What is still weak

- Rhythm varies about 30% less than in human speech, so long sentences sound flat.
- The sound comes from Kitten's Spanish, Russian and German speakers, so a slight accent is possible.
- No native speaker has judged the voices yet. All numbers here come from machines.
- Digits and abbreviations are not read out.
