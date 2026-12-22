"""Single-utterance timing probe for qwen3-tts on this Mac's CPU."""
import sys, time
import numpy as np
import torch

print("threads", torch.get_num_threads(), flush=True)
t0 = time.time()
from qwen_tts import Qwen3TTSModel
print(f"import {time.time()-t0:.1f}s", flush=True)

model = Qwen3TTSModel.from_pretrained(
    "Qwen/Qwen3-TTS-12Hz-0.6B-Base",
    device_map="cpu", dtype=torch.float32, attn_implementation="sdpa",
)
print(f"load {time.time()-t0:.1f}s", flush=True)

ref_wav = "ops/kaggle/qwen3-ref/dataset/ref.wav"
ref_text = open("ops/kaggle/qwen3-ref/dataset/ref.txt").read().strip()
text = sys.argv[1] if len(sys.argv) > 1 else "Hola, esto es una prueba."
lang = sys.argv[2] if len(sys.argv) > 2 else "Spanish"

t = time.time()
wavs, sr = model.generate_voice_clone(
    text=text, language=lang, ref_audio=ref_wav, ref_text=ref_text,
)
print(f"generate {time.time()-t:.1f}s -> {len(wavs)} wav(s), sr={sr}", flush=True)
for w in wavs:
    print("secs", len(np.asarray(w)) / sr, flush=True)
