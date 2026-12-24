#!/usr/bin/env python3
"""Dual-ASR media-lane validation probe.

Runs the project's two local ASR lanes over arbitrary licensed media and
reports agreement metrics:

- primary: parakeet-ultra via transcribe.cpp (training.realign.UltraEngine)
- second: local parakeet-server OpenAI-compatible endpoint
  (eval.ttseval.asr.qwen_subprocess_asr-style multipart POST)

For items with backing text (archive.org .asr.srt pseudo-labels, subtitles,
etc.) pass --reference; otherwise the two ASR hypotheses are compared to each
other as a consistency signal. This is a probe, not the admission lattice:
it emits evidence for lane decisions, not shard manifests.
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import time
import urllib.request
import uuid
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from training.admit import cer_wer, decode_pcm, normalize_text  # noqa: E402
from training.realign import UltraEngine  # noqa: E402

PARAKEET_URL = "http://127.0.0.1:8471/v1/audio/transcriptions"
PARAKEET_MODEL = "tdt-0.6b-v3"


def parse_srt(path: Path) -> str:
    text = path.read_text(encoding="utf-8", errors="replace")
    blocks = []
    for block in re.split(r"\n\s*\n", text):
        lines = [ln.strip() for ln in block.splitlines() if ln.strip()]
        if not lines:
            continue
        # Drop numeric cue index and timestamp lines; keep caption text.
        payload = []
        for ln in lines:
            if re.fullmatch(r"\d+", ln):
                continue
            if "-->" in ln:
                continue
            payload.append(re.sub(r"<[^>]+>", "", ln))
        if payload:
            blocks.append(" ".join(payload))
    return " ".join(blocks)


def parakeet_server_transcribe(pcm: np.ndarray, sample_rate: int, lang: str,
                               url: str = PARAKEET_URL, timeout: int = 1800,
                               chunk_seconds: float = 300.0) -> dict:
    sr = 16000
    if sample_rate != sr:
        # decode_pcm already targets 16k; keep guard for direct callers.
        from eval.ttseval.asr.whisper_asr import _resample_linear
        pcm = _resample_linear(pcm, sample_rate, sr)
    pcm16 = np.clip(pcm, -1.0, 1.0)
    pcm16 = (pcm16 * 32767.0).astype(np.int16)
    chunk = max(1, int(chunk_seconds * sr))
    texts = []
    errors = []
    t0 = time.time()
    for start in range(0, len(pcm16), chunk):
        piece = pcm16[start:start + chunk]
        wav_bytes = pcm16_to_wav(piece, sr)
        boundary = "----devin" + uuid.uuid4().hex
        body = (
            f"--{boundary}\r\n"
            f'Content-Disposition: form-data; name="file"; filename="audio.wav"\r\n'
            f"Content-Type: audio/wav\r\n\r\n"
        ).encode() + wav_bytes + (
            f"\r\n--{boundary}\r\n"
            f'Content-Disposition: form-data; name="model"\r\n\r\n'
            f"{PARAKEET_MODEL}\r\n"
            f"--{boundary}--\r\n"
        ).encode()
        req = urllib.request.Request(url, data=body,
                                     headers={"Content-Type": f"multipart/form-data; boundary={boundary}"})
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                result = json.loads(resp.read())
            texts.append(result.get("text", ""))
        except Exception as exc:
            errors.append({"start_s": round(start / sr, 3), "error": f"{type(exc).__name__}: {exc}"})
    text = " ".join(t for t in texts if t).strip()
    return {"text": text, "elapsed_s": round(time.time() - t0, 3),
            "chunks": len(range(0, len(pcm16), chunk)), "chunk_errors": errors,
            "raw_keys": ["text"]}


def pcm16_to_wav(pcm16: np.ndarray, sample_rate: int) -> bytes:
    import io
    import wave
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sample_rate)
        w.writeframes(pcm16.tobytes())
    return buf.getvalue()


def ultra_transcribe(engine: UltraEngine, pcm: np.ndarray, lang: str) -> dict:
    t0 = time.time()
    try:
        result = engine.session.run(
            pcm,
            language=lang,
            timestamps="none",
        )
        return {
            "ok": True,
            "text": result.text,
            "language": result.language,
            "words": len(result.words),
            "segments": len(result.segments),
            "speaker_segments": len(result.speaker_segments),
            "speakers": sorted({s.speaker_id for s in result.speaker_segments}),
            "speaker_seconds": round(sum((s.t1_ms - s.t0_ms) for s in result.speaker_segments) / 1000.0, 3),
            "elapsed_s": round(time.time() - t0, 3),
            "timings": str(result.timings),
        }
    except Exception as exc:
        return {"ok": False, "error": f"{type(exc).__name__}: {exc}", "elapsed_s": round(time.time() - t0, 3)}


def score_pair(reference: str, hypothesis: str, lang: str) -> dict:
    ref = normalize_text(reference, lang)
    hyp = normalize_text(hypothesis, lang)
    cer, wer = cer_wer(ref, hyp)
    return {"cer": round(cer, 4), "wer": round(wer, 4), "ref_words": len(ref.split()), "hyp_words": len(hyp.split())}


def ffprobe_duration(path: Path) -> float:
    out = subprocess.run(["ffprobe", "-v", "quiet", "-print_format", "json",
                          "-show_format", str(path)], capture_output=True, text=True, timeout=30)
    try:
        return float(json.loads(out.stdout).get("format", {}).get("duration", 0.0))
    except Exception:
        return 0.0


def validate_file(path: Path, lang: str, reference_path: Path | None,
                  engine: UltraEngine, args) -> dict:
    t0 = time.time()
    sr, pcm = decode_pcm(path)
    duration = len(pcm) / sr
    if args.max_seconds and duration > args.max_seconds:
        pcm = pcm[: int(args.max_seconds * sr)]
        duration = args.max_seconds

    ultra = ultra_transcribe(engine, pcm, lang)
    second = {"backend": "parakeet-server", "model": PARAKEET_MODEL}
    if args.no_second:
        second["skipped"] = True
    else:
        try:
            second.update(parakeet_server_transcribe(pcm, sr, lang, url=args.parakeet_url,
                                                     timeout=args.timeout,
                                                     chunk_seconds=args.second_chunk_seconds))
            second["ok"] = bool(second.get("text"))
            second["partial"] = bool(second.get("chunk_errors"))
        except Exception as exc:
            second["ok"] = False
            second["error"] = f"{type(exc).__name__}: {exc}"

    report = {
        "path": str(path),
        "lang": lang,
        "duration_s": round(duration, 3),
        "sample_rate": sr,
        "reference": str(reference_path) if reference_path else None,
        "ultra": ultra,
        "second": second,
        "wall_s": round(time.time() - t0, 3),
    }

    hyp_ultra = ultra.get("text", "")
    hyp_second = second.get("text", "")
    if reference_path:
        ref_text = parse_srt(reference_path) if reference_path.suffix.lower() in {".srt", ".vtt"} else reference_path.read_text(encoding="utf-8", errors="replace")
        report["reference_scores"] = {
            "ultra": score_pair(ref_text, hyp_ultra, lang),
            "second": score_pair(ref_text, hyp_second, lang),
        }
        report["cross_asr"] = score_pair(hyp_ultra, hyp_second, lang)
    else:
        report["cross_asr"] = score_pair(hyp_ultra, hyp_second, lang) if hyp_ultra and hyp_second else None

    # Cheap usability signals for lanes without backing text.
    if hyp_ultra:
        report["ultra_words_per_sec"] = round(len(hyp_ultra.split()) / max(duration, 1e-6), 3)
    if hyp_second:
        report["second_words_per_sec"] = round(len(hyp_second.split()) / max(duration, 1e-6), 3)
    return report


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("inputs", nargs="+", type=Path, help="audio/video files to validate")
    ap.add_argument("--lang", default="en")
    ap.add_argument("--reference", type=Path, default=None,
                    help="single reference file for one input, or a JSON map {input: ref}")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--max-seconds", type=float, default=0.0)
    ap.add_argument("--no-second", action="store_true")
    ap.add_argument("--parakeet-url", default=PARAKEET_URL)
    ap.add_argument("--timeout", type=int, default=1800)
    ap.add_argument("--second-chunk-seconds", type=float, default=300.0,
                    help="chunk size for the parakeet-server lane; the server drops long uploads")
    args = ap.parse_args()

    refs = {}
    if args.reference:
        if args.reference.suffix == ".json":
            refs = {Path(k): Path(v) for k, v in json.loads(args.reference.read_text()).items()}
        elif len(args.inputs) == 1:
            refs = {args.inputs[0]: args.reference}
        else:
            raise SystemExit("--reference with multiple inputs must be a JSON map")

    reports = []
    with UltraEngine() as engine:
        for path in args.inputs:
            print(f"[validate] {path}", file=sys.stderr, flush=True)
            rep = validate_file(path, args.lang, refs.get(path), engine, args)
            reports.append(rep)
            print(json.dumps({"path": rep["path"], "duration_s": rep["duration_s"],
                              "ultra_ok": rep["ultra"].get("ok"),
                              "second_ok": rep["second"].get("ok"),
                              "cross_asr": rep.get("cross_asr"),
                              "reference_scores": rep.get("reference_scores")},
                             ensure_ascii=False), flush=True)
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(json.dumps({"reports": reports}, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
