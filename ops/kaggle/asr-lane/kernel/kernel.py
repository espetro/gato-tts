"""tiny-tts remote ASR eval lane: transcribe packaged eval audio with Qwen3-ASR.

Reads manifest.jsonl + audio/ from the attached dataset, transcribes every
utterance with Qwen/Qwen3-ASR (0.6B default, 1.7B via QWEN_ASR_SIZE env baked
at push time), and writes transcripts.jsonl + timing.json to /kaggle/working.
Everything lands in files; stdout is only a progress log.
"""

import json
import os
import subprocess
import sys
import time
import wave
from pathlib import Path

T0 = time.time()
WORK = Path("/kaggle/working")
MODEL_SIZE = os.environ.get("QWEN_ASR_SIZE", "0.6b")
MODELS = {"0.6b": "Qwen/Qwen3-ASR-0.6B", "1.7b": "Qwen/Qwen3-ASR-1.7B"}
LANGUAGE_NAMES = {"en": "English", "es": "Spanish", "fr": "French", "de": "German", "ko": "Korean"}


def log(msg):
    print(f"[{time.time() - T0:7.1f}s] {msg}", flush=True)


def find_input_dir(root="/kaggle/input"):
    root = Path(root)
    if not root.is_dir():
        raise RuntimeError(f"{root} does not exist; no dataset was mounted")
    candidates = sorted(root.glob("**/manifest.jsonl"))
    if not candidates:
        seen = []
        for d in sorted(root.iterdir()):
            seen.append(d.name + "/" if d.is_dir() else d.name)
            if d.is_dir():
                seen.extend("  " + c.name for c in sorted(d.iterdir())[:20])
        raise RuntimeError(f"no manifest.jsonl under {root}; mounted contents: {seen}")
    return candidates[0].parent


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


def main():
    log("== locate dataset ==")
    data_dir = find_input_dir()
    log(f"dataset dir: {data_dir}")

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

    repo = MODELS[MODEL_SIZE]
    cc = torch.cuda.get_device_capability(0)
    dtype = torch.bfloat16 if cc[0] >= 8 else torch.float16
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

    audio_dir = data_dir / "audio"
    if not audio_dir.is_dir():
        import zipfile

        zips = list(data_dir.glob("*.zip"))
        if zips:
            log(f"extracting {zips[0].name}")
            with zipfile.ZipFile(zips[0]) as z:
                z.extractall(data_dir)
        audio_dir = data_dir / "audio"
    if not audio_dir.is_dir():
        raise RuntimeError(f"no audio dir under {data_dir}: {sorted(p.name for p in data_dir.iterdir())}")
    manifest = [json.loads(l) for l in (data_dir / "manifest.jsonl").read_text().splitlines() if l.strip()]
    log(f"{len(manifest)} utterances")

    out_path = WORK / "transcripts.jsonl"
    timing_path = WORK / "timing.json"
    n_done = 0
    gpu_seconds = 0.0
    errors = []
    with out_path.open("w") as out:
        for m in manifest:
            utt_id = m["utterance_id"]
            wav_name = Path(m["audio_path"]).name
            wav_path = data_dir / "audio" / wav_name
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
                out.write(json.dumps({
                    "utterance_id": utt_id,
                    "lang": m["lang"],
                    "category": m["category"],
                    "reference": m["reference"],
                    "hypothesis": hyp,
                    "backend": f"qwen3-asr-{MODEL_SIZE}",
                    "seconds": round(dt, 3),
                }, ensure_ascii=False) + "\n")
                out.flush()
                n_done += 1
                log(f"{utt_id}: {dt:.2f}s hyp={hyp[:60]!r}")
            except Exception as e:  # keep going; record the failure
                errors.append({"utterance_id": utt_id, "error": repr(e)[:500]})
                log(f"{utt_id}: ERROR {e!r}")

    timing_path.write_text(json.dumps({
        "model": repo,
        "model_size_requested": MODEL_SIZE,
        "dtype": str(dtype),
        "device": torch.cuda.get_device_name(0),
        "utterances": n_done,
        "errors": errors,
        "gpu_seconds_inference": round(gpu_seconds, 3),
        "wall_seconds_total": round(time.time() - T0, 3),
    }, indent=2))
    log(f"done: {n_done} transcribed, {len(errors)} errors, wall {time.time() - T0:.0f}s")


if __name__ == "__main__":
    main()
