# Data sources

Every source below allows commercial use and lets us publish the weights under Apache-2.0. We don't train on ShareAlike, NonCommercial or NoDerivatives material, on output of GPL phonemizers, or on recordings whose licence we couldn't establish.

## Speech in the published voices

| Language | Source | Licence | Used |
|---|---|---|---|
| Catalan | [Common Voice 16.1 Catalan](https://huggingface.co/datasets/xaviviro/common_voice_16_1_ca_up_5), clips with more than five up-votes, revision `3dd67d5c` | CC0 1.0 | 23.6 h, 19,524 clips, 18 speakers with a Central accent |
| Basque | [Common Voice 17.0 Basque](https://huggingface.co/datasets/fsicoli/common_voice_17_0), revision `8262c16b` | CC0 1.0 | 13.8 h, 10,611 clips, 20 speakers |
| Galician | [CRPIH_UVigo-GL-Voices](https://doi.org/10.5281/zenodo.8027725), by CRPIH and the GTM group at atlanTTic, University of Vigo | CC BY 4.0 | 16.2 h, 11,979 clips, 3 speakers |
| Polish | [Common Voice 17.0 Polish](https://huggingface.co/datasets/fsicoli/common_voice_17_0), revision `8262c16b`, and [The MC Speech Dataset](https://huggingface.co/datasets/czyzi0/the-mc-speech-dataset), revision `f963f819` | CC0 1.0, both | 22.3 h, 22 speakers |
| Dutch | [Common Voice 17.0 Dutch](https://huggingface.co/datasets/fsicoli/common_voice_17_0), revision `8262c16b` | CC0 1.0 | 21.8 h, 27 speakers |

The Common Voice copies are third-party mirrors of Mozilla's releases. We check every downloaded archive against the checksum its host publishes.

Common Voice 17.0 also has enough speech for Indonesian (24.3 h from 19) and Greek (7.7 h from 27, nearly all men). Those sets are prepared, but no voice is published yet.

## Models we build on

| What | Licence | Used for |
|---|---|---|
| [Kitten TTS 2 Pico](https://huggingface.co/KittenML/kitten-tts-2-pico), revision `a5632dea` | Apache-2.0 | Starting weights, part of the sound decoder, half of each voice, and the synthetic Spanish we mix in. KittenML does not say what it was trained on |
| [DPDFNet2](https://github.com/ceva-ip/DPDFNet) | Apache-2.0 | Removes room noise from pauses in the training recordings |

Whisper large-v3-turbo (MIT), UTMOS22 (MIT) and the [Piper voices](https://huggingface.co/rhasspy/piper-voices) are only used for scoring. Nothing they produce goes into training.

The word lists behind the text-to-phoneme packs have their own list in [`g2p/SOURCES.md`](../g2p/SOURCES.md).

## From recordings to a training set

1. **Pick speakers.** We read the metadata first and choose the people with the most recordings and one accent. Only their clips are kept. Archives are read as a stream or one at a time, so a 100 GB source needs a few GB of disk.
2. **Keep the test apart.** 100 sentences per language are set aside before anything is downloaded. In Catalan, Basque and Polish they are read by people who are not in training. `holdout.py` also drops training clips that share four words in a row with a test sentence. It was written after the first voices, so Catalan and Galician still have overlaps, which their model cards describe.
3. **Measure each clip.** `audio_stats.py` finds where speech starts and ends, the noise floor and the bandwidth. We drop clips whose loud speech is less than 35 dB above the noise, and clips with an impossible speaking rate, which usually have the wrong text.
4. **Clean the pauses, not the speech.** We added real room noise to 24 clean clips and tried to remove it. At 35 dB, the denoiser moved the speech further from the original than the noise had (0.085 against 0.044 on our mel distance). It did help in the pauses (0.394 against 0.629). So `quiet.py` uses the denoised copy only between words, and only for noisy speakers.
5. **Level, pitch and phonemes.** `prepare.py` brings every clip to the same speech level at 24 kHz, measures pitch with WORLD, and writes the phonemes with our own rules.
6. **Align.** `align.py` trains a small aligner on the set itself to learn when each phoneme is spoken. It needs no outside aligner or pronunciation model.

Audiobooks work too. `book_cut.py` lines up a whole chapter with its text and cuts it into sentences.
