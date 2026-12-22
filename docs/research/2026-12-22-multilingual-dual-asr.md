# Multilingual dual ASR: qwen3-asr-0.6b as the second lane

Date: 2026-12-22.

## Decision

The second lane runs locally on CPU. On one 9.86 s Korean clip (ko-urls-001), Qwen3-ASR-0.6B float32 loaded in 8.0 s and transcribed in 12.0 s on the first call and 3.6 s on the second, with 4 threads and a load average between 15 and 45. The full 14-utterance melo ko lane took 81.6 s of wall time including the model load. The threshold for choosing local inference was about 20 minutes, so a remote kernel plus ingest is not needed for suites of this size.

qwen-asr 0.0.6 pins transformers 4.57.6 and the project venv is on 5.x, so `qwen3:` starts a worker process from a separate venv and sends it one clip at a time (`eval/ttseval/asr/qwen_subprocess_asr.py`, `qwen_worker.py`). The metric id is `cer/qwen3-asr-0.6b` or `wer/qwen3-asr-0.6b`, the same as the remote lane, and the M0 gate already classes it as the `qwen` family. The older in-process `qwen:` backend is unchanged for GPU workers, except that both now raise on an unknown language where `qwen:` used to autodetect. Both lanes take the language from the suite.

## Commands

```bash
ops/setup_qwen_asr_venv.sh [DIR]      # once; export TTSEVAL_QWEN_ASR_PYTHON=DIR/bin/python if DIR is not <repo>/.venv-qwen-asr

ttseval matrix --synth <spec> --lang es|fr|de|ko --asr faster-whisper:small --asr qwen3:0.6b --runtime <r> --hardware mac

ttseval transcribe <run-dir> --asr qwen3:0.6b
ttseval ingest-asr <run-dir> <run-dir>/transcripts-qwen3-asr-0.6b.jsonl --backend qwen3-asr-0.6b --normalization-version v4
```

The last two add the lane to a finished run without synthesizing again.

## melo ko: whisper-small against qwen3-asr-0.6b

Run `20261222T185516Z-melotts-3dcda89c`, hardtext-ko, normalization v4 (ko v1), same wavs for both. The qwen rows entered `eval/db` through `ingest-asr`. Delta is qwen minus whisper.

| utterance | cer/faster-whisper-small | cer/qwen3-asr-0.6b | delta |
| --- | --- | --- | --- |
| ko-numbers-001 | 0.2273 | 0.3636 | +0.1364 |
| ko-numbers-002 | 0.2121 | 0.4242 | +0.2121 |
| ko-dates-001 | 0.0000 | 0.0000 | +0.0000 |
| ko-dates-002 | 0.0000 | 0.5000 | +0.5000 |
| ko-currency-001 | 0.1333 | 0.0667 | -0.0667 |
| ko-ordinals-001 | 0.0357 | 0.1429 | +0.1071 |
| ko-urls-001 | 0.7021 | 0.7021 | +0.0000 |
| ko-emails-001 | 0.7027 | 0.7027 | +0.0000 |
| ko-phones-001 | 0.1667 | 0.1000 | -0.0667 |
| ko-abbrev-001 | 0.1200 | 0.2000 | +0.0800 |
| ko-names-001 | 0.2121 | 0.0909 | -0.1212 |
| ko-longform-001 | 0.0637 | 0.0245 | -0.0392 |
| ko-punctuation-001 | 0.0000 | 0.0000 | +0.0000 |
| ko-codemix-001 | 0.4848 | 0.4848 | +0.0000 |
| mean (n=14) | 0.2186 | 0.2716 | +0.0530 |

Averages of the same rows, split by whether the reference contains a digit:

| subset | n | whisper-small | qwen3-0.6b |
| --- | --- | --- | --- |
| reference has digits | 9 | 0.1775 | 0.2777 |
| reference has no digits | 5 | 0.2927 | 0.2606 |

## Reading the numbers

qwen writes numbers as Korean words. On ko-dates-002 it heard the sentence correctly (`천구백구십구 년 십이 월 이십오 일`) and scored 0.50 because the reference has `1999년 12월 25일`. ko v1 leaves spoken number words out of scope, so the higher qwen mean does not show that melo is worse than 0.2186, or that qwen is the weaker recognizer.

On the five references without digits qwen is lower by 0.032, mostly on the foreign names (0.2121 to 0.0909) and the longform passage (0.0637 to 0.0245). That is the part of the whisper score this comparison can attribute to whisper. It is small, and this measurement cannot say how much of the whole 0.2186 is whisper weakness.

Three rows (URL, email, codemix) give nearly or exactly the same CER on both lanes and add 0.135 to the whisper mean of 0.2186. Their references are in Latin script and both recognizers answer in Hangul. For codemix both write `소프트웨어` and `하드웨어` for `software` and `hardware`, which looks like a correct reading scored as 0.48. The URL and email hypotheses are also garbled, so part of those two may be real melo errors. A second ASR cannot separate these; reading-form references could.

Some errors show up in both lanes and probably belong to melo. On ko-numbers-002 whisper has `2, 사형 3, 118` and qwen has `이 사영삼 백십팔` for `2,403,118`, which suggests melo breaks the number at the commas. On ko-numbers-001 qwen hears `1, 200만 흔 일곱` for `1,247` while whisper writes `1, 247`. whisper's digit formatting may be hiding a misreading there, as it did in the pocket adjudication (`2026-12-22-pocket-numbers-adjudication.md`), but nobody has listened to the clip to confirm it.

## es, fr, de smoke check

One utterance each (`*-numbers-001`) from the existing piper runs, through `run_matrix` with a temporary db, so none of this is in `eval/db` and it ranks nothing.

| lang | whisper-small WER | qwen3-0.6b WER |
| --- | --- | --- |
| es | 0.6000 | 1.5000 |
| fr | 0.3000 | 0.9000 |
| de | 0.7778 | 0.4444 |

qwen spelled out the numbers in all three (`mille deux cent quarante-sept` for `1.247`), and the es, fr and de normalizers do not map number words to digits either.

## Validity assessment

The single-ASR caveat shrinks a little for Korean text without digits or Latin script, where two independent families now broadly agree. It does not shrink for numeric or mixed-script text. There the two lanes differ by output format, or agree for a reason unrelated to the audio.

Worse-of-two is not ready as a gating number for es, fr, de or ko. It would often gate on qwen's spelled-out numbers. The M0 gate requires only `en` and reports missing dual ASR on other languages as a warning, and this change leaves that alone. Before multilingual thresholds, the normalizers need spoken-number handling (a new normalization version with a migration note), and the URL, email and codemix references need a decision on reading forms. qwen3-asr-1.7b was not run here.
