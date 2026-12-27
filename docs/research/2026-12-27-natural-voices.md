# Why our voices sound robotic, and what fixes it

Date: 2026-12-27. Status: causes found, fix chosen, no retraining needed.

## Question

The published Catalan, Basque and Galician models are about as intelligible as the human test recordings for the female voice, but they sound robotic and stutter. Kitten TTS 2 Pico, which they start from, does not. What did our training break?

## How it was measured

`ops/pico/natural.py` predicts a listener's rating (1 to 5) with UTMOS22. It was trained mostly on English, so scores are only compared within one language and on the same sentences. It is a guide, not a replacement for listening. Word errors come from Whisper large-v3-turbo.

## What we found

**1. Our training damaged the part that makes the sound.** Kitten's decoder turns phonemes, pitch and loudness into audio. We trained it for thousands of steps mostly on spectrogram distance, and that blurs it.

| Galician and Catalan, 8 sentences each | Predicted rating |
|---|---|
| Catalan, our model and our decoder, Kitten's own voices | 1.33 to 1.46 |
| Catalan, our model with Kitten's decoder, our female voice | 2.68 |
| Catalan, our model with Kitten's decoder, Kitten's Sofia | 2.62 |
| Galician, our model with Kitten's decoder, our female voice | 2.35 |
| Galician, our model with Kitten's decoder, Kitten's Sofia | 2.50 |

For reference, on 12 sentences: the published Catalan voices score 1.41 (female) and 1.26 (male), the published Galician female voice 1.83, and Galician human recordings 3.66.

What it is not: giving the model the durations, pitch and loudness of a real recording does not help (Catalan 1.30 to 1.36), and the export to 5 MB does not hurt (the full precision model scores the same).

The training log hid this. The spectrogram loss on Spanish kept improving, even past Kitten's own, while the sound got worse.

**2. Half of our voices pulls the sound down.** A voice is 256 numbers: 128 for how it sounds, 128 for rhythm and pitch. Replacing only our sound half with Kitten's raises the rating by about 0.5 (Galician, one speaker: 2.17 to 2.64). Replacing only the rhythm half does nothing (2.15).

**3. The pitch data has holes, mostly in male voices.** The pitch tracker finds no pitch in 14 to 27% of the vowel frames of several male speakers (59% for Basque cv11m), against 1 to 5% for good female ones. The decoder turns a frame without pitch into noise, so a voice trained on this stutters. `train.py` now fills holes and octave errors inside voiced sounds.

**4. The rhythm is too even.** Durations vary about 30% less than in human speech. The alignment gives 14% of the sounds a single frame, against 2.5% in our output. Not fixed yet.

## What others do

- StyleTTS 2, the design Kitten follows, trains its decoder with adversarial critics from the start. Its users report distortion and pops when the training stretches are too short, and good results with clean single-speaker recordings.
- Kokoro credits audio quality and hours per voice, more than the number of speakers.
- Piper fine-tunes one speaker from an existing voice.

We did the opposite on all three: critics from scratch and late, 1.6 second stretches, and up to 18 volunteers per language.

## What we tried

Ratings and word errors on the same 30 Catalan sentences, female / male. "Kitten's sound" means the sound half of Kitten's two female or two male Spanish voices, averaged, with the rhythm half of our own speakers. Word errors are averages per sentence, as on the model cards.

| Catalan | Rating | Word errors |
|---|---|---|
| Human recordings (noisy) | 2.52 | 15.1% |
| Piper, 63 MB | 3.43 | 14.5% |
| Published model | 1.44 / 1.26 | 16.3% / 18.8% |
| 50% Kitten's decoder, Kitten's sound | 2.36 / 2.42 | 14.7% / 17.1% |
| **60% Kitten's decoder, Kitten's sound** | **2.53 / 2.65** | **16.2% / 19.4%** |
| 70% Kitten's decoder, Kitten's sound | 2.67 / 2.79 | 19.1% / 19.6% |

**Averaging the two decoders wins.** Our decoder started as Kitten's, so the two can be averaged weight by weight. The blur is mostly gone and the pronunciation stays. It costs nothing: no training, same size. `ops/pico/blend.py` does it.

More of Kitten sounds better and is understood less well: 70% gets 3.5 points more words wrong than 50% (95% range 0.9 to 6.2, both voices together). Catalan ships at 60%. Galician and Basque ship at 70%, because it cost them no clarity on their 30 sentences:

| 70% average, word errors | Published | Averaged | Human |
|---|---|---|---|
| Galician, female / male | 17.1% / 25.5% | 17.3% / 22.1% | 17.4% |
| Basque, female / male | 39.0% / 45.9% | 40.3% / 40.1% | 30.7% |

The shares were picked on 30 of the 100 test sentences, so the full scores below are slightly flattering.

**Training again with Kitten's decoder frozen is no better.** Galician, one speaker (Sabela): 2.32 after 500 steps and 2.17 after 1,000, with 20.9% and 21.6% word errors on the 30 sentences, against 20.8% for simply putting Kitten's decoder back.

**Critics that already know real speech were too slow to judge.** With a stretch long enough to matter the run needed 18 seconds per step on the 8 GB Mac, and it ran out of memory three times before that. Stopped, never scored. This is not evidence that critics do not help.

## Release check

The exported file, all 100 test sentences for word errors, 50 of them for the rating. Female / male.

| Language | Rating before | Rating now | Human rating | Word errors before | Word errors now | Human word errors |
|---|---|---|---|---|---|---|
| Catalan, 60% | 1.43 / 1.26 | 2.52 / 2.66 | 2.46 | 18.2% / 20.0% | 20.8% / 20.3% | 17.3% |
| Galician, 70% | 1.85 / 1.24 | 2.68 / 3.04 | 3.77 | 19.3% / 25.7% | 19.0% / 23.4% | 18.2% |
| Basque, 70% | 1.47 / 1.25 | 2.49 / 2.68 | 2.43 | 38.4% / 40.8% | 39.0% / 41.4% | 35.2% |

The Catalan female voice lost some clarity: 2.7 points more words wrong (95% range 0.3 to 5.2). The male voice did not (+0.3, range -2.9 to +3.5). The 30 sentences used to pick the share had not shown that loss.

## What stays weak

- The rhythm is still flatter than in human speech.
- The voices now sound like Kitten's Spanish speakers, so a slight Spanish accent is possible. No native speaker has listened yet.
- UTMOS22 is a machine's guess. It agreed with the complaint that started this work, but only listening settles it.
