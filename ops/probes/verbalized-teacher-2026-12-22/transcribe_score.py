"""Transcribe probe audio with faster-whisper-small and score it.

Probe measurements only: everything stays under out/. Scores use
ttseval.score.error_rate at normalization v4, computed twice per clip:

- vs the ORIGINAL suite reference (digits) — comparable to lane scores
- vs the VERBALIZED input text — measures fidelity to what was spoken

The es/fr/de v1 normalizers fold locale digits but deliberately do NOT
convert spoken number words, so a hypothesis that comes back as words
scores badly against the digit reference even when the audio is perfect.
Both scores are reported; the doc interprets them.
"""

import json
import sys
import wave
from pathlib import Path

import numpy as np

from ttseval.asr.base import load_backend
from ttseval.score import error_rate

HERE = Path(__file__).resolve().parent
OUT = HERE / "out"
AUDIO = OUT / "audio"


def read_wav(path: Path):
    with wave.open(str(path), "rb") as w:
        frames = w.readframes(w.getnframes())
        rate = w.getframerate()
        ch = w.getnchannels()
        sw = w.getsampwidth()
    if ch != 1 or sw != 2:
        raise ValueError(f"expected mono 16-bit wav: {path} ({ch}ch {sw}B)")
    return np.frombuffer(frames, dtype=np.int16).astype(np.float32) / 32767.0, rate


def main():
    # Positional args: <utterances.json> <manifest.jsonl> <scores.jsonl>
    # <transcripts.jsonl> [asr-backend]. Defaults reproduce the es/fr/de run.
    utterances_path = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "probe_utterances.json"
    manifest_path = Path(sys.argv[2]) if len(sys.argv) > 2 else OUT / "synth_manifest.jsonl"
    scores_path = Path(sys.argv[3]) if len(sys.argv) > 3 else OUT / "scores.jsonl"
    transcripts_path = Path(sys.argv[4]) if len(sys.argv) > 4 else OUT / "transcripts.jsonl"
    backend_name = sys.argv[5] if len(sys.argv) > 5 else "faster-whisper:small"

    rows = json.loads(utterances_path.read_text())
    ref_by_id = {r["id"]: r for r in rows}
    manifest = [
        json.loads(l)
        for l in manifest_path.read_text().splitlines()
        if l.strip()
    ]
    manifest = [m for m in manifest if m.get("status") == "ok"]

    backend = load_backend(backend_name)
    transcripts = []
    scores = []
    for m in manifest:
        pcm, rate = read_wav(Path(m["audio_path"]))
        hyp = backend.transcribe(pcm, rate, m["lang"])
        ref_row = ref_by_id[m["utterance_id"]]
        target_ref = ref_row["reference"] if m["variant"] == "raw" else ref_row["verbalized"]
        score_vs_input = error_rate(target_ref, hyp, m["lang"], "v4")
        score_vs_orig = error_rate(ref_row["reference"], hyp, m["lang"], "v4")
        transcripts.append(
            {
                "utterance_id": m["utterance_id"],
                "variant": m["variant"],
                "lang": m["lang"],
                "hypothesis": hyp,
            }
        )
        scores.append(
            {
                "utterance_id": m["utterance_id"],
                "variant": m["variant"],
                "lang": m["lang"],
                "category": ref_row["category"],
                "wer_vs_original_ref": round(score_vs_orig, 4),
                "wer_vs_spoken_input": round(score_vs_input, 4),
                "hypothesis": hyp,
            }
        )
        print(
            f"{m['utterance_id']:>18} {m['variant']:>4}  "
            f"vs_orig={score_vs_orig:.3f}  vs_input={score_vs_input:.3f}  {hyp[:80]}",
            flush=True,
        )

    transcripts_path.write_text(
        "".join(json.dumps(t, ensure_ascii=False) + "\n" for t in transcripts)
    )
    scores_path.write_text(
        "".join(json.dumps(s, ensure_ascii=False) + "\n" for s in scores)
    )
    print(f"wrote {len(scores)} rows", flush=True)


if __name__ == "__main__":
    sys.exit(main())
