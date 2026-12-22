# Kaggle remote ASR eval lane: Qwen3-ASR on T4

Date: 2026-12-22. Builds the second, independent ASR family required by the M0 gate (two recognizers, gate on the worse). Lane 1 is faster-whisper-small local; this lane is Qwen3-ASR on a Kaggle GPU kernel. Status at write time: lane built and pushed, kernel still QUEUED (see stall finding below); transcripts not yet produced, db rows pending.

## Architecture

1. **Dataset (private):** `joqsocjoq/tiny-tts-asr-audio-en-piper` holds `manifest.jsonl` (copied from `eval/runs/<run>/manifest.jsonl`) and `audio.zip` (the run's wavs, 20 files, 4.3 MB). Created with `kaggle datasets create`, audio added via `kaggle datasets version --dir-mode zip` because folder upload skips directories without the flag.
2. **Kernel (private script):** `joqsocjoq/tiny-tts-asr-lane`, source in `ops/kaggle/asr-lane/kernel/`. `kernel-metadata.json` sets `enable_gpu: true`, `machine_shape: "NvidiaTeslaT4"`, `enable_internet: true`, `is_private: true`, `dataset_sources: ["joqsocjoq/tiny-tts-asr-audio-en-piper"]`. The script asserts CUDA is available and prints `nvidia-smi` device names (the machine_shape trap check), pip-installs `qwen-asr==0.0.6`, loads `Qwen/Qwen3-ASR-0.6B` (1.7B selectable via `QWEN_ASR_SIZE` env at push time) in fp16 on sm_75, transcribes every manifest utterance, and writes `transcripts.jsonl` + `timing.json` to `/kaggle/working`.
3. **Ingestion:** `ttseval ingest-asr <run_dir> <transcripts.jsonl> --backend qwen3-asr-0.6b` joins hypotheses to the run manifest by `utterance_id` and appends `wer/qwen3-asr-0.6b` utterance + aggregate rows to `eval/db/results.jsonl` with `normalization_version: v2`, through the same `append_row` path as the matrix. Code in `eval/ttseval/ingest.py`, CLI in `cli.py`, tests in `eval/tests/test_ingest.py`.

## Exact commands

```bash
# package (already done for the piper en run)
mkdir -p ops/kaggle/asr-lane/dataset/audio
cp eval/runs/<run_id>/audio/*.wav ops/kaggle/asr-lane/dataset/audio/
cp eval/runs/<run_id>/manifest.jsonl ops/kaggle/asr-lane/dataset/

# upload
set -a; . ./.env; set +a; unset KAGGLE_KEY
kaggle datasets create -p ops/kaggle/asr-lane/dataset
kaggle datasets version -p ops/kaggle/asr-lane/dataset -m "add audio wavs" --dir-mode zip

# run
kaggle kernels push -p ops/kaggle/asr-lane/kernel
kaggle kernels status joqsocjoq/tiny-tts-asr-lane   # poll
kaggle kernels output joqsocjoq/tiny-tts-asr-lane -p ops/kaggle/asr-lane/out

# ingest + score
.venv/bin/ttseval ingest-asr eval/runs/<run_id> ops/kaggle/asr-lane/out/transcripts.jsonl --backend qwen3-asr-0.6b
```

## GPU queue stall finding (2026-12-22)

`kaggle kernels push` succeeded at ~10:09 UTC (kernel version 1). The kernel sat at `KernelWorkerStatus.QUEUED` for 25+ minutes of polling (10:09 to past 10:34 UTC) without starting. The account's other GPU kernel, `tiny-tts-training-pilot` (pushed 10:28 UTC by the training worker), is also QUEUED, so this is an account/platform-level GPU queue stall, not specific to this lane. Per the task's 20-minute rule this is reported as a finding rather than waited out. No GPU seconds were consumed; quota is untouched while queued. Next step when the queue moves: `kaggle kernels output` -> `ttseval ingest-asr` -> fill in the cost sheet below.

## Cost sheet (to fill on completion)

- Wall time push->COMPLETE: pending
- GPU seconds consumed: pending (timing.json in kernel output has per-utterance and total inference seconds)
- Model download: Qwen3-ASR-0.6B ~1.2 GB from HF per run (weights are not cached between kernels; each push re-downloads)
- Extrapolation to full 5-language matrix: suites are ~20-25 utterances/lang; en measured N utterances in T GPU-seconds -> per-utterance cost x ~110 utterances (5 langs) + 5 model loads. The kaggle research doc flags eval-leg quota share as a concern: at T4 quota pricing (~30 h/week pool shared with training), ASR evals must run sequentially on one GPU and the 0.6B model is the right default; 1.7B roughly doubles weight-download and inference time.

## Hardcoded vs general

- Hardcoded for this run: dataset slug, `QWEN_ASR_SIZE` default `0.6b`, LANGUAGE_NAMES map (en/es/fr/de/ko, same as `eval/ttseval/asr/qwen_asr.py`), manifest/audio layout convention (`audio/<basename of manifest audio_path>`).
- General: any run directory can be packaged the same way; `ingest-asr` works for any backend string and any run with a manifest; kernel handles missing audio and per-utterance errors without aborting.

## Open items

- Kernel completion, transcripts.jsonl download, `ingest-asr` run, db rows `wer/qwen3-asr-0.6b`, cost numbers.
- If Qwen3-ASR fails on T4 for a documented reason, fallback is whisper-large-v3 in the same lane shape (per task); not needed yet since the kernel never ran.
