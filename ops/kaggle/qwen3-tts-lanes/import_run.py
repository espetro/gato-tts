"""Harvest a Qwen3-TTS Kaggle lane into the ttseval harness and score it.

The lanes kernel writes /kaggle/working/qwen3-tts-out/{manifest.jsonl,
kernel_run.json, audio/*.wav}; `kaggle kernels output` drops those files in a
local directory. This script turns that output into a standard eval run
directory (run.json + manifest.jsonl + audio/), transcribes every ok
utterance with a local ASR backend (default faster-whisper:small), and
appends scored rows through `ttseval.ingest.ingest_transcripts` — the same
append-only db path `ttseval ingest-asr` uses. Nothing is scored outside the
harness.

Usage (from repo root):

    .venv/bin/python ops/kaggle/qwen3-tts-lanes/import_run.py <kernel-out-dir> \
        [--run-id ID] [--asr faster-whisper:small] [--skip-transcribe]
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "eval"))

from ttseval.ingest import ingest_transcripts  # noqa: E402
from ttseval.matrix import environment_metadata, hash_json, new_run_id  # noqa: E402
from ttseval.report import DEFAULT_RUNS_DIR  # noqa: E402


def find_lane_output(path: Path) -> Path:
    """Locate the directory holding manifest.jsonl + audio/ + kernel_run.json."""
    candidates = [path]
    if (path / "qwen3-tts-out").is_dir():
        candidates.insert(0, path / "qwen3-tts-out")
    for c in candidates:
        if (c / "manifest.jsonl").is_file() and (c / "audio").is_dir():
            return c
    raise SystemExit(f"no manifest.jsonl + audio/ found under {path} (or its qwen3-tts-out/)")


def build_run_dir(lane_out: Path, run_dir: Path, run_id: str, kernel_meta: dict) -> dict:
    run_dir.mkdir(parents=True, exist_ok=True)
    if (run_dir / "run.json").exists():
        raise SystemExit(f"run dir already exists: {run_dir}")
    audio_dst = run_dir / "audio"
    audio_dst.mkdir()

    synth_name = kernel_meta.get("synth_name") or _synth_name(kernel_meta.get("model", ""))
    langs = sorted({json.loads(l)["lang"] for l in (lane_out / "manifest.jsonl").read_text().splitlines() if l.strip()})
    config = {
        "synth": synth_name,
        "langs": langs,
        "asr": [],
        "runtime": f"kaggle-{(kernel_meta.get('device') or 'cpu').lower().replace(' ', '-')}-{kernel_meta.get('dtype', 'fp16')}-sdpa",
        "hardware": (kernel_meta.get("device") or "kaggle-cpu").lower().replace(" ", "-"),
        "checkpoint": kernel_meta.get("model"),
        "quantization": kernel_meta.get("dtype", "float16"),
        "seed": None,
        "max_utterances": None,
        "normalization_version": None,  # filled by ingest default (current NORMALIZATION_VERSION)
        "suite_hashes": {},
        "remote": {
            "kernel": "joqsocjoq/tiny-tts-qwen3-tts-lanes",
            "device": kernel_meta.get("device"),
            "torch": kernel_meta.get("torch"),
            "ref_text": kernel_meta.get("ref_text"),
            "wall_seconds": kernel_meta.get("wall_seconds"),
            "kernel_run": kernel_meta,
        },
    }
    from ttseval.score import NORMALIZATION_VERSION
    from ttseval.suite import suite_hash

    config["normalization_version"] = NORMALIZATION_VERSION
    config["suite_hashes"] = {lang: suite_hash(lang) for lang in langs}
    config_hash = hash_json(config)

    (run_dir / "run.json").write_text(
        json.dumps(
            {
                "run_id": run_id,
                "created_at": time.time(),
                "config": config,
                "config_hash": config_hash,
                "environment": environment_metadata(),
                "imported_from": str(lane_out),
            },
            indent=2,
            ensure_ascii=False,
        )
        + "\n"
    )

    rows = []
    for line in (lane_out / "manifest.jsonl").read_text().splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        row["run_id"] = run_id
        rel = row.get("audio_path")
        if rel:
            src = lane_out / rel
            dst = audio_dst / Path(rel).name
            shutil.copy2(src, dst)
            row["audio_path"] = str(dst)
        rows.append(row)
    with (run_dir / "manifest.jsonl").open("w") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    return {"run_id": run_id, "rows": len(rows), "ok": sum(1 for r in rows if r.get("status") == "ok")}


def _synth_name(model_id: str) -> str:
    """'Qwen/Qwen3-TTS-12Hz-0.6B-Base' -> 'qwen3-tts-0.6b'."""
    tail = model_id.rsplit("-", 2)
    size = tail[-2].lower() if len(tail) >= 2 else "unknown"
    return f"qwen3-tts-{size}"


def transcribe(run_dir: Path, asr_spec: str, out_path: Path) -> int:
    from ttseval.asr.base import load_backend

    backend = load_backend(asr_spec)
    import soundfile as sf

    rows = [json.loads(l) for l in (run_dir / "manifest.jsonl").read_text().splitlines() if l.strip()]
    n = 0
    with out_path.open("w") as f:
        for row in rows:
            if row.get("status") != "ok" or not row.get("audio_path"):
                continue
            pcm, sr = sf.read(row["audio_path"], dtype="float32")
            if pcm.ndim > 1:
                pcm = pcm.mean(axis=1)
            t0 = time.time()
            hyp = backend.transcribe(pcm, int(sr), row["lang"])
            f.write(json.dumps({"utterance_id": row["utterance_id"], "lang": row["lang"], "hypothesis": hyp}, ensure_ascii=False) + "\n")
            n += 1
            print(f"  {row['utterance_id']}: {time.time() - t0:.1f}s -> {hyp[:80]!r}", flush=True)
    return n


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("lane_out", type=Path, help="directory from `kaggle kernels output` (contains qwen3-tts-out/)")
    ap.add_argument("--run-id", help="stable run id; generated when omitted")
    ap.add_argument("--asr", default="faster-whisper:small", help="local ASR spec for transcription")
    ap.add_argument("--skip-transcribe", action="store_true")
    ap.add_argument("--transcripts", type=Path, help="existing transcripts.jsonl to ingest instead of transcribing")
    args = ap.parse_args()

    lane_out = find_lane_output(args.lane_out)
    kernel_meta = {}
    meta_path = lane_out / "kernel_run.json"
    if meta_path.is_file():
        kernel_meta = json.loads(meta_path.read_text())

    stamp_model = _synth_name(kernel_meta.get("model", "qwen3-tts"))
    run_id = args.run_id or new_run_id(stamp_model)
    run_dir = DEFAULT_RUNS_DIR / run_id
    info = build_run_dir(lane_out, run_dir, run_id, kernel_meta)
    print(f"run_dir: {run_dir} ({info['ok']}/{info['rows']} utterances ok)")

    transcripts_path = args.transcripts
    if transcripts_path is None and not args.skip_transcribe:
        transcripts_path = run_dir / f"transcripts-{load_backend_name(args.asr)}.jsonl"
        n = transcribe(run_dir, args.asr, transcripts_path)
        print(f"transcribed {n} utterances -> {transcripts_path}")

    if transcripts_path is not None:
        summary = ingest_transcripts(run_dir, transcripts_path, backend=load_backend_name(args.asr))
        print(f"ingest: {summary['utterance_rows']} utterance rows, matched {summary['matched']}")
        for lang, metrics in summary["languages"].items():
            for metric, agg in metrics.items():
                print(f"  {lang} {metric}: mean={agg['mean']:.4f} max={agg['max']:.4f} n={agg['n']}")
        if summary["missing_in_transcripts"]:
            print(f"  missing: {summary['missing_in_transcripts']}")
    return 0


def load_backend_name(asr_spec: str) -> str:
    from ttseval.asr.base import load_backend

    return load_backend(asr_spec).name


if __name__ == "__main__":
    raise SystemExit(main())
