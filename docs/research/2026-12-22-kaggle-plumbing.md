# Kaggle plumbing verification: push, poll, download, platform facts

Date: 2026-12-22. Measured, not desk research. One private CPU script kernel
(`joqsocjoq/tiny-tts-plumbing-probe`, kernel_type `script`) pushed via the `kaggle`
CLI (uv tool, v2.2.6), polled to COMPLETE, output downloaded. Kernel source and
metadata live in `ops/kaggle/plumbing-probe/`; raw log at
`ops/kaggle/plumbing-probe/out/tiny-tts-plumbing-probe.log`.

## Measured answers

- Internet access: **YES** to both `pypi.org` and `huggingface.co` (TCP 443 + HTTPS 200). The biggest open gap from the 2026-12-21 research is closed: `enable_internet: true` in kernel-metadata.json works on this phone-verified account.
- torch preinstall: `2.11.0+cpu`, `torch.version.cuda = None`, `cuda.is_available() = False`. This is the **CPU image**; the GPU image almost certainly ships a cu build (the XTTS-v2 Kaggle project observed torch 2.11.0+cu130), but that is UNVERIFIED until a GPU kernel runs. Do not assume the CPU probe's torch applies to the GPU session.
- flash-attn: **NOT importable** in the current CPU image. Confirms the research doc's assumption; keep SDPA fallback, install only behind a flag if ever needed.
- `/kaggle/working` disk: **21.0 GB total, 20.9 GB free** (matches the documented ~20 GB).
- CPU/RAM: 4 cores, 31.3 GB RAM (matches documented CPU session specs).
- Platform: Linux 6.18.67+ x86_64, Python 3.13.18.
- Push-to-output wall time: **~60-90 s** end to end (push returned in 1.7 s, status went RUNNING -> COMPLETE within ~80 s including queue and nbconvert of the results HTML). Kernel script itself ran ~15 s.

## Failure modes and traps hit

- None blocking. One push, one COMPLETE, zero retries.
- Notable non-obvious behavior: for a **script** kernel, `kaggle kernels output` downloaded only `tiny-tts-plumbing-probe.log` — a JSON-lines stream of `{stream_name, time, data}` records — plus Kaggle's nbconvert stderr noise (`mistune`/`nbconvert` SyntaxWarnings are Kaggle-side, harmless). There was no separate stdout file; **the log IS the stdout**. The pilot must parse this JSONL, not expect plain text.
- `machine_shape` trap from the kaggle-cli issues did not apply (CPU kernel needs no shape). `enable_internet` was honored on first push; no evidence of the data-source field-dropping bug since no sources were attached. Both remain open for the GPU pilot push.
- Auth: `KAGGLE_API_TOKEN` (KGAT bearer) from repo-root `.env` worked with zero extra config; no `~/.kaggle/kaggle.json` needed. `unset KAGGLE_KEY` was a no-op (only `KAGGLE_API_TOKEN` exists in .env).

## Verified end-to-end command sequence (what the pilot reuses)

```bash
cd <kernel-dir>                       # contains kernel.py + kernel-metadata.json
set -a; . /path/to/tiny-tts/.env; set +a; unset KAGGLE_KEY

kaggle kernels push -p .              # returns "Kernel version N successfully pushed"
kaggle kernels status <user>/<slug>   # poll until KernelWorkerStatus.COMPLETE|ERROR
kaggle kernels output <user>/<slug> -p out   # writes <slug>.log (JSONL stdout/stderr)
```

Notes for reuse:

- `kernel-metadata.json` fields that mattered and worked: `id`, `code_file`, `kernel_type: "script"`, `is_private: true`, `enable_gpu`, `enable_internet: true`. Empty `dataset_sources`/`kernel_sources`/`model_sources` arrays were accepted.
- For the GPU pilot: set `"enable_gpu": true` and add `"machine_shape": "NvidiaTeslaT4"` — but verify post-push via `kaggle kernels status`/metadata GET whether the shape survived, given the known CLI issue that `machine_shape` can be silently dropped. If dropped, the kernel lands on CPU and `nvidia-smi` assertions in the script will catch it.
- Parse output log as JSONL: each line is `{"stream_name": "stdout"|"stderr", "time": <sec>, "data": "..."}`.
- CPU kernels cost zero GPU quota; GPU quota only burns while a GPU session runs.
- Keep pushes human-scale (1-2 per verification, per ToS reading in the 2026-12-21 doc). Poll with sleeps of ~20-30 s; a 100-step smoke will take far longer than this probe's ~80 s.

## GPU image probe (2026-12-22, second push)

Kernel `joqsocjoq/tiny-tts-gpu-probe`, source in `ops/kaggle/gpu-probe/`,
metadata: `kernel_type: "script"`, `is_private: true`, `enable_gpu: true`,
`machine_shape: "NvidiaTeslaT4"`, `enable_internet: true`.

**Result: never ran.** Pushed at 11:01:45 local; polled `kaggle kernels status`
every 60 s for the full 20-minute window allowed by the task. Status stayed
`KernelWorkerStatus.QUEUED` the entire time (last check ~11:22, ~20 min queued,
zero transitions to RUNNING). This confirms the product-feedback reports of
multi-hour T4 queue stalls on free tier — GPU capacity is contended and a
queued kernel gives no signal about whether `machine_shape` was honored.

What this means for the pilot:

- **GPU queue wait is the dominant uncertainty**, not runtime. A "Save & Run
  All" or API push can sit QUEUED indefinitely; the orchestrator must poll with
  a long horizon (tens of minutes to hours) and treat QUEUED as a normal state,
  not a failure. The 20-minute cap in this task was arbitrary; real planning
  should assume queue waits of 0-? hours.
- **`machine_shape` acceptance is still unverified.** The push was accepted
  (CLI v2.2.6 returned success), but whether the kernel will actually land on a
  T4 — versus silently dropping to CPU per the known kaggle-cli issue — cannot
  be known until it runs. The probe script prints `nvidia-smi` and
  `torch.cuda.device_count()` first thing, so the first RUNNING log will
  answer it.
- The kernel remains queued on Kaggle's side and may still execute later; its
  log can be fetched any time with
  `kaggle kernels output joqsocjoq/tiny-tts-gpu-probe -p out`. If it completes,
  append the measured torch/CUDA build, nvidia-smi device count, flash-attn
  presence, fp16-vs-bf16 autocast matmul timings, and GPU-shape disk/RAM to
  this section.
- GPU quota accounting: a QUEUED kernel has consumed no measurable GPU time;
  `kaggle quota` still shows the full 30 h weekly pool (worth re-checking after
  it runs to confirm queue time is not billed).

Unmeasured, still open for the pilot's first real GPU run: torch+cu build on
the GPU image, T4 count visible to the kernel (one vs two), flash-attn on GPU
image, fp16/bf16 ratio on this exact image, GPU-shape disk/RAM.

## Erratum and artifact-freshness lesson (2026-12-22 evening)

The pilot kernel failed twice with an identical ForkError across versions 1-4, at first attributed to a platform behavior where Kaggle executes stale queued versions. That attribution was wrong. Verified mechanism: `kaggle kernels push` triggers execution of exactly the bytes pushed, promptly (status flipped COMPLETE -> QUEUED within seconds of a push experiment). The real defect was ours: `kernel_template.py` was fixed in f2306d1 but the pushed artifact `build/kernel.py` was never regenerated, so versions 2-4 all executed the same pre-fix bytes. Three process holes compounded: the build/ directory was covered by a gitignore pattern so the staleness never showed in `git status`; the push path has no freshness check; and verification compared the template rather than the pushed artifact. Fixes landed: build/ is now committed (gitignore exception), `test_build_directory_is_fresh` fails if build/ differs from a fresh assembly, and the verification rule is now "diff the artifact, never the source". The generalizable platform facts stand: push triggers execution, queue waits for GPU are multi-hour in the afternoon, and `kaggle kernels status` cannot distinguish versions of the same kernel.
