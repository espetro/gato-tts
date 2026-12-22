"""Local CPU proof of the ko datagen lane (real qwen3-tts, real whisper).

Synthesizes >=4 ko clips through training/ko_datagen.run_datagen with the
Qwen3-TTS-12Hz-0.6B-Base teacher on CPU fp32 (the ~8x-realtime lane measured
2026-12-22), two distinct clone voices, the duration + ASR-CER gates, and
the balanced shard manifest write. Writes everything under out/; wavs are
gitignored. Nothing touches eval/.
"""

import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
sys.path.insert(0, str(REPO))

OUT = HERE / "out"
SHARD = OUT / "shard"
TEXTS = HERE / "proof_texts.jsonl"
VOICES_JSON = HERE / "proof_voices.json"

REF_EN_WAV = REPO / "ops/kaggle/qwen3-ref/dataset/ref.wav"
REF_EN_TEXT = (REPO / "ops/kaggle/qwen3-ref/dataset/ref.txt").read_text().strip()
MELO_RUN = REPO / "eval/runs/20261222T183603Z-melotts-1127a656"
MELO_WAV = MELO_RUN / "audio/melotts-ko-numbers-002.wav"
MELO_TEXT = "인구는 10년 동안 2,403,118명에서 2,511,006명으로 늘었습니다."


def main():
    import torch
    from training.ko_datagen import (
        Voice, load_text_jobs, qwen_clone_synthesizer,
        whisper_transcriber, run_datagen)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = "bf16" if device == "cuda" else "fp32"
    print(f"device={device} dtype={dtype}", flush=True)

    voices = [
        Voice(voice_id="proof-en-piper", kind="clone",
              ref_audio=str(REF_EN_WAV), ref_text=REF_EN_TEXT,
              source="piper en-homographs-001 (eval run, CC-BY corpus)"),
        Voice(voice_id="proof-ko-melo", kind="clone",
              ref_audio=str(MELO_WAV), ref_text=MELO_TEXT,
              source="melotts-ko eval wav (synthetic ref, proof only)"),
    ]
    VOICES_JSON.write_text(json.dumps(
        [{"voice_id": v.voice_id, "kind": v.kind, "ref_audio": v.ref_audio,
          "ref_text": v.ref_text, "source": v.source} for v in voices],
        ensure_ascii=False, indent=2))

    jobs = load_text_jobs(TEXTS)
    print(f"{len(jobs)} texts, {len(voices)} voices", flush=True)

    t0 = time.time()
    synth = qwen_clone_synthesizer(device=device, dtype=dtype)
    print(f"model loaded {time.time() - t0:.0f}s", flush=True)

    transcriber = whisper_transcriber(model_size="small", device="cpu",
                                      compute_type="int8")

    result = run_datagen(
        jobs, voices, SHARD, synth, limit=6, seed=0, language="Korean",
        lang="ko", transcriber=transcriber, max_cer=0.30,
        oversample=1.0, balance_fraction=None,
        teacher_model="Qwen/Qwen3-TTS-12Hz-0.6B-Base",
        text_source="proof-handwritten",
        on_progress=lambda m: print(m, flush=True))
    print(json.dumps(result, indent=2, ensure_ascii=False), flush=True)

    # report: manifest rows + CERs
    for line in (SHARD / "datagen_clips.jsonl").read_text().splitlines():
        row = json.loads(line)
        print(f"{row['job_id']} voice={row['voice_id']} "
              f"dur={row['duration']} cer={row['cer']} "
              f"kept={row['kept']} in_shard={row['in_shard']}", flush=True)
    print(f"done in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
