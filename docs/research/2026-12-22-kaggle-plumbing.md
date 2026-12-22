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
