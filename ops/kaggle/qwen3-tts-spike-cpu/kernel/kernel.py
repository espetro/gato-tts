"""Feasibility spike: Qwen3-TTS-12Hz-0.6B-Base voice clone on a Kaggle T4.

Smallest possible proof: install qwen-tts, load the 0.6B Base checkpoint,
clone the reference voice from the attached dataset (ref.wav + ref.txt, a
3.5 s piper-en utterance from eval/runs), and synthesize one English and one
Korean line. All artifacts go to /kaggle/working/out; stdout is MARK lines.
"""

import json
import subprocess
import sys
import time
from pathlib import Path

T0 = time.time()
WORK = Path("/kaggle/working")
OUT = WORK / "out"


def log(msg):
    print(f"[{time.time() - T0:7.1f}s] {msg}", flush=True)


def mark(step, **fields):
    print("MARK " + json.dumps({"step": step, "t": round(time.time() - T0, 3), **fields}), flush=True)


def find_input_file(name):
    for p in sorted(Path("/kaggle/input").rglob(name)):
        return p
    raise RuntimeError(f"{name} not found under /kaggle/input")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "qwen-tts", "soundfile"], check=True)
    mark("deps_installed")

    import torch
    import soundfile as sf
    from qwen_tts import Qwen3TTSModel

    log(f"torch {torch.__version__} cuda={torch.version.cuda} available={torch.cuda.is_available()}")
    if torch.cuda.is_available():
        log(subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv"], capture_output=True, text=True).stdout)
    mark("cuda_check", cuda=torch.cuda.is_available())

    ref_wav = str(find_input_file("ref.wav"))
    ref_text = find_input_file("ref.txt").read_text().strip()
    mark("ref_found", ref_wav=ref_wav, ref_text=ref_text)

    dtype = torch.float16 if torch.cuda.is_available() else torch.float32
    model = Qwen3TTSModel.from_pretrained(
        "Qwen/Qwen3-TTS-12Hz-0.6B-Base",
        device_map="cuda:0" if torch.cuda.is_available() else "cpu",
        dtype=dtype,
        attn_implementation="sdpa",
    )
    mark("model_loaded")

    cases = [
        ("en-spike", "The quick brown fox jumps over the lazy dog near the river bank.", "English"),
        ("ko-spike", "회의는 내일 오전 아홉 시에 시작합니다.", "Korean"),
    ]
    results = []
    for name, text, lang in cases:
        t0 = time.time()
        wavs, sr = model.generate_voice_clone(
            text=text, language=lang, ref_audio=ref_wav, ref_text=ref_text
        )
        dt = time.time() - t0
        path = OUT / f"{name}.wav"
        sf.write(str(path), wavs[0], sr)
        results.append({"name": name, "lang": lang, "text": text, "sr": sr, "seconds": dt, "wav": str(path)})
        mark("synth_done", name=name, seconds=round(dt, 2), sr=sr)

    (OUT / "spike_results.json").write_text(json.dumps(results, indent=2))
    mark("done")


if __name__ == "__main__":
    main()
