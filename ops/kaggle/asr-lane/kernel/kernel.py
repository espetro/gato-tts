"""tiny-tts remote ASR eval lane: transcribe packaged eval audio with Qwen3-ASR.

Reads every manifest.jsonl + audio/ tree under the attached dataset(s)
(one subdirectory per eval run, e.g. kitten-pico/manifest.jsonl),
transcribes every utterance with Qwen/Qwen3-ASR (0.6B and 1.7B by default;
QWEN_ASR_SIZES env at push time selects a subset), and writes one
transcripts-<run>-<size>.jsonl per run per model size plus timing.json to
/kaggle/working. Everything lands in files; stdout is only a progress log.
"""

import json
import os
import subprocess
import sys
import time
import wave
import zipfile
from pathlib import Path

T0 = time.time()
WORK = Path("/kaggle/working")
MODEL_SIZES = [s.strip() for s in os.environ.get("QWEN_ASR_SIZES", "0.6b,1.7b").split(",") if s.strip()]
MODELS = {"0.6b": "Qwen/Qwen3-ASR-0.6B", "1.7b": "Qwen/Qwen3-ASR-1.7B"}
LANGUAGE_NAMES = {"en": "English", "es": "Spanish", "fr": "French", "de": "German", "ko": "Korean"}


def log(msg):
    print(f"[{time.time() - T0:7.1f}s] {msg}", flush=True)


def _describe_mount(root):
    seen = []
    for d in sorted(root.iterdir()):
        seen.append(d.name + "/" if d.is_dir() else d.name)
        if d.is_dir():
            seen.extend("  " + c.name for c in sorted(d.iterdir())[:20])
    return seen


def find_manifests(root="/kaggle/input"):
    """Return every manifest.jsonl under the input mount, sorted.

    The dataset packs one subdirectory per eval run
    (<slug>/manifest.jsonl + <slug>/audio/*.wav). Kaggle may also wrap the
    mount in extra directories, so discovery is recursive. Raises with a
    bounded listing of the mount when nothing is found.
    """
    root = Path(root)
    if not root.is_dir():
        raise RuntimeError(f"{root} does not exist; no dataset was mounted")
    candidates = sorted(root.glob("**/manifest.jsonl"))
    if not candidates:
        raise RuntimeError(f"no manifest.jsonl under {root}; mounted contents: {_describe_mount(root)}")
    return candidates


def read_wav(path):
    import numpy as np

    with wave.open(str(path), "rb") as w:
        rate = w.getframerate()
        channels = w.getnchannels()
        frames = w.readframes(w.getnframes())
    pcm = np.frombuffer(frames, dtype=np.int16).astype(np.float32) / 32768.0
    if channels > 1:
        pcm = pcm.reshape(-1, channels).mean(axis=1)
    return pcm, rate


def resample_linear(pcm, src, dst):
    import numpy as np

    duration = len(pcm) / src
    n_out = int(duration * dst)
    x_old = np.linspace(0, duration, num=len(pcm), endpoint=False)
    x_new = np.linspace(0, duration, num=n_out, endpoint=False)
    return np.interp(x_new, x_old, pcm).astype(np.float32)


def load_jobs(root="/kaggle/input"):
    """Resolve each manifest to (slug, manifest rows, audio dir)."""
    jobs = []
    for manifest_path in find_manifests(root):
        mdir = manifest_path.parent
        slug = mdir.name
        audio_dir = mdir / "audio"
        if not audio_dir.is_dir():
            zips = sorted(mdir.glob("*.zip")) + sorted(mdir.glob("audio/*.zip"))
            for z in zips:
                log(f"extracting {z}")
                with zipfile.ZipFile(z) as zf:
                    zf.extractall(mdir)
            audio_dir = mdir / "audio"
        if not audio_dir.is_dir():
            raise RuntimeError(f"no audio dir for manifest {manifest_path}; contents: {sorted(p.name for p in mdir.iterdir())}")
        rows = [json.loads(l) for l in manifest_path.read_text().splitlines() if l.strip()]
        log(f"{slug}: {len(rows)} utterances, audio at {audio_dir}")
        jobs.append({"slug": slug, "rows": rows, "audio_dir": audio_dir})
    return jobs


def transcribe_job(model, job, model_tag):
    """Transcribe one run's manifest; returns (rows, errors, gpu_seconds)."""
    import torch

    out_rows = []
    errors = []
    gpu_seconds = 0.0
    audio_dir = job["audio_dir"]
    for m in job["rows"]:
        utt_id = m["utterance_id"]
        wav_path = audio_dir / Path(m["audio_path"]).name
        if not wav_path.exists():
            errors.append({"utterance_id": utt_id, "error": f"missing {wav_path}"})
            continue
        try:
            pcm, rate = read_wav(wav_path)
            if rate != 16000:
                pcm = resample_linear(pcm, rate, 16000)
                rate = 16000
            torch.cuda.synchronize()
            t0 = time.time()
            results = model.transcribe(
                audio=(pcm.astype("float32"), int(rate)),
                language=LANGUAGE_NAMES.get(m["lang"]),
                return_time_stamps=False,
            )
            torch.cuda.synchronize()
            dt = time.time() - t0
            gpu_seconds += dt
            hyp = results[0].text.strip() if results else ""
            out_rows.append({
                "utterance_id": utt_id,
                "lang": m["lang"],
                "category": m["category"],
                "reference": m["reference"],
                "hypothesis": hyp,
                "backend": f"qwen3-asr-{model_tag}",
                "seconds": round(dt, 3),
            })
            log(f"{job['slug']}/{utt_id}: {dt:.2f}s hyp={hyp[:60]!r}")
        except Exception as e:  # keep going; record the failure
            errors.append({"utterance_id": utt_id, "error": repr(e)[:500]})
            log(f"{job['slug']}/{utt_id}: ERROR {e!r}")
    return out_rows, errors, gpu_seconds


def main():
    log("== locate dataset ==")
    jobs = load_jobs()
    log(f"{len(jobs)} run manifest(s): {[j['slug'] for j in jobs]}")

    log("== platform asserts ==")
    log(subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv"],
                       capture_output=True, text=True, timeout=30).stdout.strip())
    import torch

    log(f"torch {torch.__version__} cuda={torch.version.cuda} available={torch.cuda.is_available()}")
    if not torch.cuda.is_available():
        raise RuntimeError("GPU requested but torch.cuda.is_available() is False; machine_shape may have been dropped")
    for i in range(torch.cuda.device_count()):
        p = torch.cuda.get_device_properties(i)
        log(f"device{i}: {p.name} cc={p.major}.{p.minor} mem={p.total_memory / 1e9:.1f}GB")
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")

    log("== install qwen-asr ==")
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "qwen-asr==0.0.6"], check=True)

    from qwen_asr import Qwen3ASRModel

    cc = torch.cuda.get_device_capability(0)
    dtype = torch.bfloat16 if cc[0] >= 8 else torch.float16

    timing = {"device": torch.cuda.get_device_name(0), "dtype": str(dtype), "sizes": {}}
    for size in MODEL_SIZES:
        repo = MODELS[size]
        log(f"loading {repo} dtype={dtype} device=cuda:0")
        t_load = time.time()
        model = Qwen3ASRModel.from_pretrained(
            repo,
            dtype=dtype,
            device_map="cuda:0",
            max_inference_batch_size=1,
            max_new_tokens=1024,
        )
        log(f"model loaded in {time.time() - t_load:.1f}s")

        size_timing = {"model": repo, "runs": {}}
        for job in jobs:
            rows, errors, gpu_seconds = transcribe_job(model, job, size)
            out_path = WORK / f"transcripts-{job['slug']}-{size}.jsonl"
            with out_path.open("w") as out:
                for r in rows:
                    out.write(json.dumps(r, ensure_ascii=False) + "\n")
            log(f"{job['slug']}/{size}: wrote {out_path.name} ({len(rows)} rows, {len(errors)} errors)")
            size_timing["runs"][job["slug"]] = {
                "utterances": len(rows),
                "errors": errors,
                "gpu_seconds_inference": round(gpu_seconds, 3),
            }
        timing["sizes"][size] = size_timing

        del model
        torch.cuda.empty_cache()

    timing["wall_seconds_total"] = round(time.time() - T0, 3)
    (WORK / "timing.json").write_text(json.dumps(timing, indent=2))
    log(f"done: wall {time.time() - T0:.0f}s")


if __name__ == "__main__":
    main()
