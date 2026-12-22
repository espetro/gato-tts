"""Feasibility spike v2: find a working dtype for Qwen3-TTS-12Hz-0.6B-Base on T4.

v1 (fp16+sdpa) died in generate_voice_clone with a device-side assert
("probability tensor contains inf/nan/<0" in multinomial sampling). This
version tries each candidate dtype in a subprocess so a poisoned CUDA
context cannot take down the sweep: bfloat16 first, then float32. The first
dtype that synthesizes one English + one Korean line wins; results land in
/kaggle/working/out/dtype-<dtype>/{en,ko}-spike.wav + result.json.
"""

import json
import os
import subprocess
import sys
import time
from pathlib import Path

T0 = time.time()
WORK = Path("/kaggle/working")
OUT = WORK / "out"

DTYPES = ["bfloat16", "float32"]


def log(msg):
    print(f"[{time.time() - T0:7.1f}s] {msg}", flush=True)


def mark(step, **fields):
    print("MARK " + json.dumps({"step": step, "t": round(time.time() - T0, 3), **fields}), flush=True)


def find_input_file(name):
    for p in sorted(Path("/kaggle/input").rglob(name)):
        return p
    raise RuntimeError(f"{name} not found under /kaggle/input")


def normalize_ref_wav(src: Path, dst: Path):
    import soundfile as sf
    import numpy as np

    data, sr = sf.read(str(src), dtype="float32")
    peak = float(np.abs(data).max())
    if peak > 0.99:
        data = data * (0.99 / peak)
    sf.write(str(dst), data, sr)
    return {"src_peak": peak, "out": str(dst)}


def worker(dtype_name: str) -> int:
    """Runs inside a subprocess; exit 0 on success, 1 on failure."""
    import torch
    import soundfile as sf
    from qwen_tts import Qwen3TTSModel

    dtype = getattr(torch, dtype_name)
    outdir = OUT / f"dtype-{dtype_name}"
    outdir.mkdir(parents=True, exist_ok=True)

    ref_wav = str(WORK / "ref_norm.wav")
    ref_text = find_input_file("ref.txt").read_text().strip()

    model = Qwen3TTSModel.from_pretrained(
        "Qwen/Qwen3-TTS-12Hz-0.6B-Base",
        device_map="cuda:0",
        dtype=dtype,
        attn_implementation="sdpa",
    )

    cases = [
        ("en-spike", "The quick brown fox jumps over the lazy dog near the river bank.", "English"),
        ("ko-spike", "회의는 내일 오전 아홉 시에 시작합니다.", "Korean"),
    ]
    results = []
    for name, text, lang in cases:
        wavs, sr = model.generate_voice_clone(
            text=text, language=lang, ref_audio=ref_wav, ref_text=ref_text
        )
        import numpy as np

        wav = np.concatenate([np.asarray(w, dtype=np.float32) for w in wavs]) if len(wavs) > 1 else np.asarray(wavs[0], dtype=np.float32)
        path = outdir / f"{name}.wav"
        sf.write(str(path), wav, sr)
        results.append({"name": name, "lang": lang, "text": text, "sr": sr, "wav": str(path)})
    (outdir / "result.json").write_text(json.dumps({"dtype": dtype_name, "ok": True, "results": results}, indent=2))
    return 0


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "qwen-tts", "soundfile"], check=True)
    mark("deps_installed")

    import soundfile as sf  # noqa: F401 - ensure present for ref normalize
    info = normalize_ref_wav(find_input_file("ref.wav"), WORK / "ref_norm.wav")
    mark("ref_normalized", **info)

    import torch
    log(f"torch {torch.__version__} cuda={torch.version.cuda} available={torch.cuda.is_available()}")
    if torch.cuda.is_available():
        log(subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv"], capture_output=True, text=True).stdout)
    mark("cuda_check", cuda=torch.cuda.is_available())

    script = Path(__file__).resolve()
    summary = {}
    for dtype_name in DTYPES:
        env = dict(os.environ, QWEN_WORKER_DTYPE=dtype_name)
        log(f"trying dtype={dtype_name}")
        proc = subprocess.run(
            [sys.executable, str(script)],
            env=env,
            capture_output=True,
            text=True,
            timeout=3600,
        )
        tail = (proc.stdout + proc.stderr).strip().splitlines()[-15:]
        ok = proc.returncode == 0
        summary[dtype_name] = {"ok": ok, "returncode": proc.returncode, "tail": tail}
        mark("dtype_result", dtype=dtype_name, ok=ok, rc=proc.returncode)
        if ok:
            break

    (OUT / "dtype_sweep.json").write_text(json.dumps(summary, indent=2))
    mark("done", winner=next((d for d, v in summary.items() if v["ok"]), None))


if __name__ == "__main__":
    if os.environ.get("QWEN_WORKER_DTYPE"):
        sys.exit(worker(os.environ["QWEN_WORKER_DTYPE"]))
    main()
