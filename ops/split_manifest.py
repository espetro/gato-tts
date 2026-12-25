#!/usr/bin/env python3
"""Split a precomputed-latents manifest into train/valid by source video.

Splitting by video, not by clip, keeps the same speaker and recording out of
both sides. Writes <out-stem>_{train,valid}.jsonl plus the _latents twins and
meta next to the source, because latents_file paths are manifest-relative.

Usage: .venv/bin/python ops/split_manifest.py <merged_manifest_latents.jsonl> [--valid-videos 40]
"""
import argparse
import hashlib
import json
import shutil
from pathlib import Path


def split(rows: list[dict], valid_videos: int) -> tuple[list[dict], list[dict]]:
    videos = sorted({r["yodas_video_id"] for r in rows},
                    key=lambda v: hashlib.sha256(v.encode()).hexdigest())
    held = set(videos[:valid_videos])
    return ([r for r in rows if r["yodas_video_id"] not in held],
            [r for r in rows if r["yodas_video_id"] in held])


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("manifest", type=Path)
    ap.add_argument("--valid-videos", type=int, default=40)
    args = ap.parse_args()
    rows = [json.loads(line) for line in args.manifest.open()]
    meta = args.manifest.with_suffix(".meta.json")
    for name, part in zip(("train", "valid"), split(rows, args.valid_videos)):
        for suffix in ("", "_latents"):
            out = args.manifest.with_name(f"split_{name}{suffix}.jsonl")
            out.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in part))
        shutil.copy2(meta, args.manifest.with_name(f"split_{name}_latents.meta.json"))
        print(f"{name}: {len(part)} clips, {len({r['yodas_video_id'] for r in part})} videos, "
              f"{sum(r['duration'] for r in part) / 3600:.1f} h")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
