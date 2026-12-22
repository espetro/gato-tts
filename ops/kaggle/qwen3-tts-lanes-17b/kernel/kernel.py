"""Qwen3-TTS baseline lanes: synthesize all hardtext suites on a Kaggle T4.

Reads hardtext-{en,es,fr,de,ko}.jsonl plus the clone reference (ref.wav,
ref.txt) from the attached dataset, loads Qwen3-TTS-12Hz-0.6B-Base (or the
1.7B via QWEN_TTS_MODEL at push time) in fp16/sdpa, voice-clones every
utterance, and writes audio/<utterance_id>.wav + manifest.jsonl +
kernel_run.json to /kaggle/working. Per-utterance failures are recorded in
the manifest, never fatal. stdout is MARK lines only.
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
OUT = WORK / "qwen3-tts-out"
AUDIO = OUT / "audio"

MODEL_ID = os.environ.get("QWEN_TTS_MODEL", "Qwen/Qwen3-TTS-12Hz-1.7B-Base")
LANGS = [s.strip() for s in os.environ.get("QWEN_TTS_LANGS", "en,es,fr,de,ko").split(",") if s.strip()]
MAX_UTT = int(os.environ.get("QWEN_TTS_MAX_UTT", "0")) or None
RUN_ID = os.environ.get("QWEN_TTS_RUN_ID", "qwen3-tts-lanes-1.7b")

LANGUAGE_NAMES = {
    "en": "English", "es": "Spanish", "fr": "French", "de": "German", "ko": "Korean",
}


def log(msg):
    print(f"[{time.time() - T0:7.1f}s] {msg}", flush=True)


def mark(step, **fields):
    print("MARK " + json.dumps({"step": step, "t": round(time.time() - T0, 3), **fields}), flush=True)


def find_input(name):
    hits = sorted(Path("/kaggle/input").rglob(name))
    if not hits:
        raise RuntimeError(f"{name} not found under /kaggle/input")
    return hits[0]


def find_inputs(pattern):
    return sorted(Path("/kaggle/input").rglob(pattern))


def wav_seconds(path):
    with wave.open(str(path), "rb") as w:
        return w.getnframes() / w.getframerate()


def main():
    AUDIO.mkdir(parents=True, exist_ok=True)

    suite_files = {p.stem.replace("hardtext-", ""): p for p in find_inputs("hardtext-*.jsonl")}
    missing = [l for l in LANGS if l not in suite_files]
    if missing:
        raise RuntimeError(f"missing suites for {missing}; found {sorted(suite_files)}")
    ref_wav = str(find_input("ref.wav"))
    ref_text = find_input("ref.txt").read_text().strip()
    mark("inputs_ready", suites=sorted(suite_files), model=MODEL_ID, langs=LANGS)

    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "qwen-tts", "soundfile"], check=True)
    mark("deps_installed")

    import torch
    import soundfile as sf
    from qwen_tts import Qwen3TTSModel

    log(f"torch {torch.__version__} cuda={torch.version.cuda} available={torch.cuda.is_available()}")
    use_cuda = torch.cuda.is_available()
    device = "cuda:0" if use_cuda else "cpu"
    # fp16 NaNs in multinomial sampling on T4 (spike v1 device-side assert);
    # bf16 verified working on sm_75, fp32 on CPU.
    dtype = torch.bfloat16 if use_cuda else torch.float32
    mark("device_ready", device=device, cuda=use_cuda)

    model = Qwen3TTSModel.from_pretrained(
        MODEL_ID,
        device_map=device,
        dtype=dtype,
        attn_implementation="sdpa",
    )
    mark("model_loaded")

    jobs = []
    for lang in LANGS:
        for line in suite_files[lang].read_text().splitlines():
            if not line.strip():
                continue
            u = json.loads(line)
            jobs.append((lang, u["id"], u["category"], u["text"]))
    if MAX_UTT:
        jobs = jobs[:MAX_UTT]
    mark("jobs_ready", count=len(jobs))

    manifest = []
    errors = []
    for i, (lang, utt_id, category, text) in enumerate(jobs):
        t0 = time.time()
        try:
            wavs, sr = model.generate_voice_clone(
                text=text,
                language=LANGUAGE_NAMES[lang],
                ref_audio=ref_wav,
                ref_text=ref_text,
            )
            import numpy as np

            wav = np.concatenate([np.asarray(w, dtype=np.float32) for w in wavs]) if len(wavs) > 1 else np.asarray(wavs[0], dtype=np.float32)
            path = AUDIO / f"{utt_id}.wav"
            sf.write(str(path), wav, sr)
            audio_seconds = wav_seconds(path)
            seconds_total = time.time() - t0
            manifest.append({
                "run_id": RUN_ID,
                "utterance_id": utt_id,
                "lang": lang,
                "category": category,
                "reference": text,
                "text": text,
                "audio_path": f"audio/{utt_id}.wav",
                "sample_rate": sr,
                "synthesis": {
                    "ttfa": None,
                    "seconds_total": seconds_total,
                    "audio_seconds": audio_seconds,
                    "rtf": seconds_total / audio_seconds if audio_seconds else None,
                    "artifact_bytes": path.stat().st_size,
                    "notes": {},
                },
                "transcriptions": [],
                "status": "ok",
            })
            mark("utt_done", i=i, id=utt_id, seconds=round(seconds_total, 2), audio_s=round(audio_seconds, 2))
        except Exception as exc:  # noqa: BLE001 - record and continue
            errors.append({"utterance_id": utt_id, "lang": lang, "error": repr(exc)})
            manifest.append({
                "run_id": RUN_ID,
                "utterance_id": utt_id,
                "lang": lang,
                "category": category,
                "reference": text,
                "text": text,
                "audio_path": None,
                "sample_rate": None,
                "synthesis": {},
                "transcriptions": [],
                "status": "error",
                "error": repr(exc),
            })
            mark("utt_error", i=i, id=utt_id, error=repr(exc)[:300])

    with (OUT / "manifest.jsonl").open("w") as f:
        for row in manifest:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    run_meta = {
        "run_id": RUN_ID,
        "model": MODEL_ID,
        "dtype": "bfloat16" if use_cuda else "float32",
        "attn": "sdpa",
        "device": torch.cuda.get_device_name(0) if use_cuda else "cpu",
        "torch": torch.__version__,
        "ref_wav": "dataset ref.wav (piper-en-homographs-001, eval run 20261222T095947Z)",
        "ref_text": ref_text,
        "langs": LANGS,
        "utterances": len(jobs),
        "ok": sum(1 for r in manifest if r["status"] == "ok"),
        "errors": errors,
        "wall_seconds": time.time() - T0,
    }
    (OUT / "kernel_run.json").write_text(json.dumps(run_meta, indent=2, ensure_ascii=False))
    mark("done", ok=run_meta["ok"], errors=len(errors), wall=round(run_meta["wall_seconds"], 1))


if __name__ == "__main__":
    main()
