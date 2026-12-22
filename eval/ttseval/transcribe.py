"""Transcribe an existing run's audio into an ingestable transcripts.jsonl.

This writes hypotheses only. Scores enter the database through
`ttseval ingest-asr`, so adding an ASR lane never re-synthesizes audio.
"""

from __future__ import annotations

import json
import wave
from pathlib import Path

import numpy as np

from ttseval.asr.base import load_backend


def read_wav(path: Path) -> tuple[np.ndarray, int]:
    with wave.open(str(path), "rb") as w:
        if w.getnchannels() != 1 or w.getsampwidth() != 2:
            raise ValueError(f"expected mono 16-bit wav: {path}")
        frames = w.readframes(w.getnframes())
        rate = w.getframerate()
    return np.frombuffer(frames, dtype=np.int16).astype(np.float32) / 32767.0, rate


def transcribe_run(run_dir: Path, asr_name: str, out: Path | None = None) -> tuple[Path, int]:
    backend = load_backend(asr_name)
    out = out or run_dir / f"transcripts-{backend.name}.jsonl"
    rows = []
    for line in (run_dir / "manifest.jsonl").read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        m = json.loads(line)
        if not m.get("audio_path"):  # synthesis failure: nothing to hear
            continue
        pcm, rate = read_wav(run_dir / "audio" / Path(m["audio_path"]).name)
        rows.append({
            "utterance_id": m["utterance_id"],
            "lang": m["lang"],
            "hypothesis": backend.transcribe(pcm, rate, m["lang"]),
            "backend": backend.name,
        })
    out.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    return out, len(rows)
