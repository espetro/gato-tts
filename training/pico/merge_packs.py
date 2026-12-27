#!/usr/bin/env python3
"""Join measured clip packs (clips.bin, index.jsonl, stats.jsonl) into one, so prepare.py reads several sources.

    uv run --project training/pico python training/pico/merge_packs.py OUT PACK PACK...
"""
import json
import shutil
import sys
from pathlib import Path


def merge(out, packs):
    out.mkdir(parents=True)
    base = clips = 0
    with (out / "clips.bin").open("wb") as fc, (out / "index.jsonl").open("w", encoding="utf-8") as fi, \
            (out / "stats.jsonl").open("w") as fs:
        for p in packs:
            rows = [json.loads(x) for x in (p / "index.jsonl").open(encoding="utf-8")]
            stats = [json.loads(x) for x in (p / "stats.jsonl").open()]
            size = (p / "clips.bin").stat().st_size
            if len(stats) != len(rows) or max(r["off"] + r["len"] for r in rows) > size:
                raise SystemExit(f"{p}: not completely fetched and measured")
            for r in rows:
                fi.write(json.dumps({**r, "off": r["off"] + base}, ensure_ascii=False) + "\n")
            for s in stats:
                fs.write(json.dumps({**s, "i": s["i"] + clips}) + "\n")
            with (p / "clips.bin").open("rb") as f:
                shutil.copyfileobj(f, fc, 1 << 24)
            base, clips = base + size, clips + len(rows)
    return clips


if __name__ == "__main__":
    print("COMPLETE", merge(Path(sys.argv[1]), [Path(p) for p in sys.argv[2:]]), "clips")
