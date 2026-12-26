# Plain text against IPA input on a Colab T4

At step 1,000 the student that reads phonemes makes far fewer word errors on plain Spanish than the one that reads spelling: 0.075 against 0.361. By step 4,000 the two are level (0.023 each). In Spanish, IPA learns faster but does not end up better.

## Setup

Both arms ran back to back on one Tesla T4 on 2026-12-26 with `ops/colab/run_arms.py train --dtype fp32`: student `w512`, batch 16, seed 1234, same manifests and loader. The only difference is `--student-text ipa-es`. The teacher reads spelling in both.

## Results at step 1,000

| Measure | Plain text | IPA |
|---|---|---|
| WER, plain suite (n=40) | 0.361 | 0.075 |
| WER, hardtext suite (n=14) | 0.741 | 0.634 |
| Held-out `val_rel_err` (0 = teacher) | 0.2996 | 0.2833 |
| Held-out `text_ratio` (1 = teacher) | 0.5428 | 0.5736 |

WER is `ttseval` with `faster-whisper:small`, seed 1, voice `es-alba`. On the plain suite IPA is better on 31 sentences, tied on 8 and worse on 1; the paired gain is 0.286 (bootstrap 95% interval 0.213 to 0.365). On hardtext the interval is -0.083 to 0.294, so that suite does not separate them.

The Colab text arm agrees with the Mac run at the same step (`val_rel_err` 0.298, WER 0.373).

## Results at step 4,000

The IPA arm continued on Colab from its step 1,000 checkpoint. The plain-text side is the Mac run at step 4,000.

| Measure | Plain text (Mac) | IPA (Colab) |
|---|---|---|
| WER, plain suite (n=40) | 0.0235 | 0.0229 |
| Perfect sentences, plain suite | 34 | 36 |
| WER, hardtext suite (n=14) | 0.408 | 0.413 |
| Held-out `val_rel_err` | 0.179 | 0.180 |
| Held-out `text_ratio` | 0.736 | 0.734 |

On the plain suite 35 sentences tie, IPA is better on 3 and worse on 2 (95% interval for the gain -0.024 to 0.022). The held-out error was already level at step 2,500 (0.209 text, 0.211 IPA). The teacher scores 0.020 on the plain suite. Two of the four IPA errors include a missing first word ("La", "El").

## Limits

- One training run per arm, one voice, one speech recogniser, no listening test.
- The step 4,000 comparison crosses machines, and the Mac run used an older data loader for its first 1,000 steps.
- The plain suite is close to its floor at step 4,000, so it cannot show small differences.
- At step 1,000 the IPA student sometimes repeats a phrase.
- Spanish spelling is close to its sounds. This says nothing yet about other languages.

## Running on Colab

- A T4 step takes 0.54 s in fp32 and 0.35 s in fp16. Loss at step 50 was the same in both (0.0715). Peak memory was 2.3 GB and 1.6 GB.
- Setup from Drive takes 2 minutes. Both arms, with validation and export, take 23.
- A run of 1,000 steps leaves about 1.4 GB on Drive per arm, mostly the four resumable checkpoints.
- Steps 1,000 to 4,000 took 34 minutes.
- In a notebook `!` line, one undefined shell `$name` stops `{DRIVE}` from being filled in for the whole line. Keep shell loops and `{DRIVE}` in separate lines.
- `files.download` took about 3 minutes for 397 MB and shows no file on the Mac until it ends.
- Deleting the runtime from an agent-driven browser timed out, probably waiting for the user's approval, so plan for the user to do it.
