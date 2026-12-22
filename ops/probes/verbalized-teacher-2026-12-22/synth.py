"""Verbalized-teacher probe: synthesize raw + verbalized variants of the
probe utterances through Qwen3-TTS-12Hz-0.6B-Base on CPU fp32, identical
voice/config to the 2026-12-22 baseline lanes (same ref.wav/ref.txt,
generate_voice_clone defaults, sdpa).

Probe measurements only: writes wavs + synth_manifest.jsonl under out/.
Nothing here touches eval/ttseval or eval/db.
"""

import json
import signal
import sys
import time
import wave
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from qwen_tts import Qwen3TTSModel

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
OUT = HERE / "out"
AUDIO = OUT / "audio"
REF_WAV = REPO / "ops/kaggle/qwen3-ref/dataset/ref.wav"
REF_TEXT = (REPO / "ops/kaggle/qwen3-ref/dataset/ref.txt").read_text().strip()
MODEL_ID = "Qwen/Qwen3-TTS-12Hz-0.6B-Base"

LANGUAGE_NAMES = {"es": "Spanish", "fr": "French", "de": "German", "ko": "Korean"}
JOB_TIMEOUT_S = 600  # Kaggle lane: ~65s/utt worst case; 10x headroom


def wav_seconds(path):
    with wave.open(str(path), "rb") as w:
        return w.getnframes() / w.getframerate()


def main():
    # Optional args: <utterances.json> <manifest.jsonl> — defaults reproduce
    # the es/fr/de run; the ko arm passes probe_utterances_ko.json and
    # synth_manifest_ko.jsonl so neither clobbers the other.
    utterances_path = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "probe_utterances.json"
    manifest_path = Path(sys.argv[2]) if len(sys.argv) > 2 else OUT / "synth_manifest.jsonl"
    AUDIO.mkdir(parents=True, exist_ok=True)
    rows = json.loads(utterances_path.read_text())
    jobs = []
    for r in rows:
        jobs.append((r["id"], "raw", r["reference"]))
        jobs.append((r["id"], "verb", r["verbalized"]))

    t0 = time.time()
    model = Qwen3TTSModel.from_pretrained(
        MODEL_ID, device_map="cpu", dtype=torch.float32, attn_implementation="sdpa"
    )
    print(f"model loaded in {time.time() - t0:.0f}s", flush=True)

    manifest = []
    for i, (utt_id, variant, text) in enumerate(jobs):
        lang = utt_id.split("-")[0]
        t = time.time()
        print(f"[{i + 1}/{len(jobs)}] {utt_id}.{variant} start", flush=True)

        def _timeout(signum, frame):
            raise TimeoutError(f"generation exceeded {JOB_TIMEOUT_S}s")

        signal.signal(signal.SIGALRM, _timeout)
        signal.setitimer(signal.ITIMER_REAL, JOB_TIMEOUT_S)
        try:
            wavs, sr = model.generate_voice_clone(
                text=text,
                language=LANGUAGE_NAMES[lang],
                ref_audio=str(REF_WAV),
                ref_text=REF_TEXT,
            )
            wav = (
                np.concatenate([np.asarray(w, dtype=np.float32) for w in wavs])
                if len(wavs) > 1
                else np.asarray(wavs[0], dtype=np.float32)
            )
            path = AUDIO / f"{utt_id}.{variant}.wav"
            sf.write(str(path), wav, sr)
            manifest.append(
                {
                    "utterance_id": utt_id,
                    "variant": variant,
                    "lang": lang,
                    "text": text,
                    "audio_path": str(path),
                    "sample_rate": sr,
                    "audio_seconds": wav_seconds(path),
                    "seconds_total": time.time() - t,
                    "status": "ok",
                }
            )
            print(f"[{i + 1}/{len(jobs)}] {utt_id}.{variant} ok {time.time() - t:.0f}s", flush=True)
        except Exception as e:  # noqa: BLE001 - probe records failures, never fatal
            manifest.append(
                {
                    "utterance_id": utt_id,
                    "variant": variant,
                    "lang": lang,
                    "text": text,
                    "status": "error",
                    "error": repr(e),
                }
            )
            print(f"[{i + 1}/{len(jobs)}] {utt_id}.{variant} ERROR {e!r}", flush=True)
        finally:
            signal.setitimer(signal.ITIMER_REAL, 0)
        manifest_path.write_text(
            "".join(json.dumps(m) + "\n" for m in manifest)
        )
    print(f"done: {len(manifest)} jobs", flush=True)


if __name__ == "__main__":
    sys.exit(main())
