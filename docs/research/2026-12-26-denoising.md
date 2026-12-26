# Removing noise from training recordings

Date: 2026-12-26. Tool: `ops/pico/quiet.py`.

## Where noise costs us

Until today nothing was removed. `audio_stats.py` measured each clip and `prepare.py` dropped the ones whose loud speech was less than 35 dB above the quietest moments.

| Language | Dropped for noise | Of | Note |
|---|---:|---:|---|
| Polish | 0.25 h | 35.3 h | recordings are already quiet |
| Dutch | 0.47 h | 33.5 h | |
| Basque | 0.02 h | 13.8 h | |
| Catalan (Common Voice) | 0.40 h | 41.7 h | |
| Greek (Common Voice) | 0.57 h | 7.4 h | the reader Penelope is at 41 dB |
| Galician | 2.25 h | 17.2 h | Iago (the only man) at 36 dB, Icía at 35 dB |
| Indonesian | 3.14 h | 25.6 h | four large speakers at 38 to 41 dB |

## Test

24 clean Galician clips got real room noise from the pauses of Iago and Icía, at 35 dB and 25 dB under the loud speech. The numbers are the mean distance to the clean original on the trainer's own mel scale, lower is better.

| Version | Speech, 35 dB | Pauses, 35 dB | Speech, 25 dB | Pauses, 25 dB |
|---|---:|---:|---:|---:|
| untouched | 0.044 / 0.036 | 0.629 / 0.578 | 0.110 / 0.092 | 0.992 / 0.936 |
| DeepFilterNet3 | 0.060 / 0.054 | 0.581 / 0.467 | 0.104 / 0.099 | 0.723 / 0.753 |
| DPDFNet2 | 0.085 / 0.068 | 0.394 / 0.456 | 0.120 / 0.101 | 0.570 / 0.765 |
| DPDFNet2 in the pauses only | 0.048 / 0.039 | 0.418 / 0.468 | 0.112 / 0.092 | 0.682 / 0.848 |

Iago's noise first, Icía's second. On 25 real clips per speaker, full DPDFNet2 took 5 to 12 dB of treble out of the three Indonesian speakers tested. Cleaning only the pauses took at most 2.7 dB. DeepFilterNet3 left Iago's own recordings almost as they were (34.6 to 35.6 dB).

## Decision

Keep the recording during speech and use DPDFNet2 (Apache-2.0) in the pauses, for the noisy speakers only. A voice boost (fixed treble and presence lift, a leveller and a limiter) is not used: every clip is already set to one speech level, and a fixed lift would teach the model a tone the speaker does not have.

No listener has judged this, and no model trained on cleaned clips has been scored yet. The check is the Galician male voice at step 5,000: its pauses should be quiet and its word error rate no worse than the recordings.
