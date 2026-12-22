# Kaggle remote ASR eval lane: Qwen3-ASR on T4

Date: 2026-12-22. Builds the second, independent ASR family required by the M0 gate (two recognizers, gate on the worse). Lane 1 is faster-whisper-small local; this lane is Qwen3-ASR on a Kaggle GPU kernel. Status: lane built and pushed; first run died on an empty `/kaggle/input` (push raced dataset processing, see below); wiring fixed, awaiting re-push. Transcripts not yet produced, db rows pending.

## Architecture

1. **Dataset (private):** `joqsocjoq/tiny-tts-asr-audio-en-piper` holds `manifest.jsonl` (copied from `eval/runs/<run>/manifest.jsonl`) and `audio/` with the run's wavs (20 files, 4.3 MB; verified via `kaggle datasets download` — plain files, no zip). Created with `kaggle datasets create`, audio added via `kaggle datasets version --dir-mode zip` because folder upload skips directories without the flag.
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

# run (push.sh waits for `kaggle datasets status` == ready, then pushes)
ops/kaggle/asr-lane/push.sh
kaggle kernels status joqsocjoq/tiny-tts-asr-lane   # poll
kaggle kernels output joqsocjoq/tiny-tts-asr-lane -p ops/kaggle/asr-lane/out

# ingest + score
.venv/bin/ttseval ingest-asr eval/runs/<run_id> ops/kaggle/asr-lane/out/transcripts.jsonl --backend qwen3-asr-0.6b
```

## Input mount failure and fix (2026-12-22, second run)

The queued kernel finally ran at ~10:37 UTC on a Tesla T4 and died at ~90 s with `RuntimeError: no manifest.jsonl found under /kaggle/input`, after the qwen-asr pip install and the 0.6B model load. Diagnosis, all verified via the kaggle CLI without printing secrets:

- **Dataset content is correct.** `kaggle datasets files` and a full `kaggle datasets download --unzip` show `manifest.jsonl` at the dataset root plus `audio/*.wav` (20 files); `kaggle datasets status` is `ready`. The `--dir-mode zip` version upload did not leave an `audio.zip`; the wavs are plain files.
- **Slug and metadata are correct.** `kernel-metadata.json` `dataset_sources` is `["joqsocjoq/tiny-tts-asr-audio-en-piper"]`, and `kaggle kernels pull --metadata` confirms the server recorded exactly that source on the pushed kernel. The pulled `kernel.py` is byte-identical to the local file.
- **Root cause: push raced dataset processing.** The dataset version's files were created at 10:09:51 UTC and the kernel was pushed in the same minute. `kaggle datasets create`/`version` return before server-side processing finishes, and a kernel version pushed in that window keeps an EMPTY `/kaggle/input` for the whole run even though `dataset_sources` is registered. The 25-minute queue delay did not help: the mount was already resolved empty at push time. This is the trap to remember — dataset readiness must be gated BEFORE `kernels push`, not discovered inside the run.

Fixes landed:

- `ops/kaggle/asr-lane/push.sh`: polls `kaggle datasets status <ref>` until it prints `ready` (20 min cap), refuses to push otherwise, then runs `kaggle kernels push`. This is now the only supported way to push the lane.
- `kernel.py`: `find_input_dir()` runs FIRST in `main()`, before pip install and the ~1.2 GB model download, so a missing mount fails in seconds instead of ~90 s. It globs `**/manifest.jsonl` recursively (was `*/`, one level only) and, on failure, raises with a bounded listing of what `/kaggle/input` actually contained.
- `ops/kaggle/asr-lane/tests/test_kernel.py`: 10 regression tests covering the metadata shape (`owner/slug` refs, gpu/machine_shape flags, code_file exists), dataset-metadata id matching, recursive `find_input_dir` on fake mount trees, the packaged dataset layout vs manifest, and the push.sh ready-gate ordering.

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

- Re-push via `ops/kaggle/asr-lane/push.sh` (dataset is already `ready`, so the gate passes immediately), then kernel completion, transcripts.jsonl download, `ingest-asr` run, db rows `wer/qwen3-asr-0.6b`, cost numbers.
- If Qwen3-ASR fails on T4 for a documented reason, fallback is whisper-large-v3 in the same lane shape (per task); not needed yet since the kernel never transcribed anything.
