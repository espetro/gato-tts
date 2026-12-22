# Kaggle remote ASR eval lane: Qwen3-ASR on T4

Date: 2026-12-22. Builds the second, independent ASR family required by the M0 gate (two recognizers, gate on the worse). Lane 1 is faster-whisper-small local; this lane is Qwen3-ASR on a Kaggle GPU kernel. Status: lane built and pushed; first run died on an empty `/kaggle/input` (push raced dataset processing, see below); wiring fixed, awaiting re-push. Transcripts not yet produced, db rows pending.

## Architecture

1. **Dataset (private):** `joqsocjoq/tiny-tts-asr-audio-en-piper` holds `manifest.jsonl` (copied from `eval/runs/<run>/manifest.jsonl`) and `audio/` with the run's wavs (20 files, 4.3 MB; verified via `kaggle datasets download`; plain files, no zip). Created with `kaggle datasets create`, audio added via `kaggle datasets version --dir-mode zip` because folder upload skips directories without the flag.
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
- **Root cause: push raced dataset processing.** The dataset version's files were created at 10:09:51 UTC and the kernel was pushed in the same minute. `kaggle datasets create`/`version` return before server-side processing finishes, and a kernel version pushed in that window keeps an EMPTY `/kaggle/input` for the whole run even though `dataset_sources` is registered. The 25-minute queue delay did not help: the mount was already resolved empty at push time. This is the trap to remember; dataset readiness must be gated BEFORE `kernels push`, not discovered inside the run.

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

- Hardcoded for this run: dataset slug(s), `QWEN_ASR_SIZES` default `0.6b,1.7b`, LANGUAGE_NAMES map (en/es/fr/de/ko, same as `eval/ttseval/asr/qwen_asr.py`), manifest/audio layout convention (`audio/<basename of manifest audio_path>`).
- General: any run directory can be packaged the same way; `ingest-asr` works for any backend string and any run with a manifest; kernel handles missing audio and per-utterance errors without aborting.

## Multi-model extension (2026-12-22, second dispatch)

The M0 `dual_asr_lane` gate needs a qwen-family transcript for every scored `(model, lang)` cell. Piper was done; the four remaining en models (kitten-pico, kitten-nano, phonon-31m, pocket) each have a 20-utterance run manifest under `eval/runs/`.

**Dataset decision: new dataset, not an extension of the piper one.** `joqsocjoq/tiny-tts-asr-audio-en-models` packs one subdirectory per run (`<slug>/manifest.jsonl` copied verbatim from the run dir + `<slug>/audio/*.wav`), staged in `ops/kaggle/asr-lane/dataset-models/`. Reasons: (a) the four runs share the same `utterance_id` namespace (`en-numbers-001` etc.), so a single flat manifest cannot feed per-run ingestion; `ingest_transcripts` joins by `utterance_id` within one run's manifest; (b) per-slug subdirs let one kernel push transcribe all four runs and emit `transcripts-<slug>-<size>.jsonl` per run, which maps 1:1 onto `ttseval ingest-asr <run_dir> <file>`; (c) the piper dataset stays untouched so the first lane run remains reproducible. `kernel.py` was generalized from `find_input_dir()` (single manifest) to `find_manifests()`/`load_jobs()` (recursive `**/manifest.jsonl`, per-manifest `audio/` dir, per-slug output files).

**Dual-size run.** `QWEN_ASR_SIZES` (default `0.6b,1.7b`) makes the kernel load each Qwen3-ASR size in turn and write `transcripts-<slug>-<size>.jsonl` for every run. Budget check against the piper run (20 utts, 33 GPU-s inference, 128 s wall incl. ~1.2 GB download): 80 utts x 2 sizes is ~4x inference plus a second ~3.4 GB download; order 10-15 min GPU, inside the 20-minute cap, so both sizes ran in one push. The 0.6B outputs are ingested as the gate lane (`--backend qwen3-asr-0.6b`, normalization v3); the 1.7B outputs stay as kernel artifacts for the size-comparison analysis and are not ingested.

**Results (kernel version 3, COMPLETE 2026-12-22 ~14:47 local).** Queue wait ~25 min (same platform stall as the piper run), then 371.5 s wall on a Tesla T4: 0.6B inference 113.9 GPU-s + 1.7B inference 111.3 GPU-s across 160 utterances, zero errors. Outputs in `ops/kaggle/asr-lane/out-models/` (`transcripts-<slug>-<size>.jsonl` x8 + `timing.json` + log). All four models ingested at normalization v3 under `wer/qwen3-asr-0.6b` (20 rows each, 80 total). M0 gate: **PASS**, `dual_asr_lane` now green; all 5 model/lang cells have whisper + qwen families at v3.

Per-model en WER at v3 (whisper-small vs qwen3-asr-0.6b, gate pairs):

| model | whisper | qwen 0.6b |
|---|---|---|
| kitten-pico | 0.1504 | 0.1407 |
| kitten-nano | 0.1307 | 0.1327 |
| phonon-31m | 0.0720 | 0.1567 |
| pocket | 0.0947 | 0.1647 |
| piper | 0.1005 | 0.1236 |

Divergence pattern: qwen's excess WER concentrates in `numbers`, `phones`, `currency`, `dates`, `ordinals`; it verbalizes digits ("one four one five five five zero one three two") where whisper emits digits, and normalization v3 does not fully equalize spoken-vs-written number forms. Worst cases: pocket `en-phones-001` (whisper 0.11 vs qwen 0.78), pocket `en-numbers-003` (0.00 vs 0.50), piper/phonon `en-phones-001` (~0.11 vs ~0.56). Reverse divergences exist too (pocket `en-emails-001`: whisper 0.43 vs qwen 0.14; whisper lowercase-dyslexic output vs qwen's clean "Dr. Martinez Lopez Research Institute dot org").

1.7B comparison (ad-hoc `error_rate` v3 vs reference, NOT ingested; artifacts only): mean WER kitten-pico 0.1316, kitten-nano 0.1267, phonon-31m 0.0873, pocket 0.1303. The 1.7B closes most of the 0.6B-vs-whisper gap on phonon-31m (0.087 vs whisper 0.072) and pocket (0.130 vs 0.095), suggesting part of the 0.6B divergence is ASR capacity on synthetic speech, not just number-format normalization. Mean inter-size hypothesis disagreement ~0.05-0.07 WER. Whether to promote a second qwen size into the db as another independent measurement is a gate-policy question, not done here.

## Open items

- ~~Re-push via `ops/kaggle/asr-lane/push.sh`~~ done for piper; multi-model push is kernel version 3.
- If Qwen3-ASR fails on T4 for a documented reason, fallback is whisper-large-v3 in the same lane shape (per task); not needed yet since the kernel never transcribed anything.
