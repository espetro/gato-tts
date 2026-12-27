#!/usr/bin/env python3
"""Keep the most-recorded speakers of a Hugging Face Common Voice parquet set.

Downloads one parquet file at a time, appends the wanted clips (original mp3
bytes) to a single pack, then deletes the parquet, so the disk never holds more
than one source file. Resumable per file.

    uv run --project training/pico python training/pico/cv_fetch.py DATASET OUT --speakers speakers.json --exclude heldout.jsonl

OUT/clips.bin   mp3 files back to back
OUT/index.jsonl one row per clip: off, len, spk, text
"""
import argparse
import hashlib
import json
import re
import shutil
import urllib.request
from pathlib import Path

import pyarrow.parquet as pq

HF = "https://huggingface.co"


def norm(text: str) -> str:
    return " ".join(re.findall(r"\w+", text.lower()))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset")
    ap.add_argument("out", type=Path)
    ap.add_argument("--speakers", type=Path, required=True, help="JSON object: client_id -> short name")
    ap.add_argument("--exclude", type=Path, required=True, help="JSONL with held-out 'text' values")
    ap.add_argument("--min-free-gb", type=float, default=20)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    spk = json.loads(a.speakers.read_text())
    held = {norm(json.loads(x)["text"]) for x in a.exclude.read_text().splitlines() if x.strip()}
    state = a.out / "state.json"
    st = json.loads(state.read_text()) if state.exists() else {}
    if "rev" not in st:
        info = json.load(urllib.request.urlopen(f"{HF}/api/datasets/{a.dataset}", timeout=60))
        st = {"dataset": a.dataset, "rev": info["sha"], "done": {}, "bin": 0, "idx": 0, "held_out": 0}
    tree = json.load(urllib.request.urlopen(
        f"{HF}/api/datasets/{a.dataset}/tree/{st['rev']}/data?limit=1000", timeout=60))
    pack, index = a.out / "clips.bin", a.out / "index.jsonl"
    for f in (x for x in tree if "train-" in x["path"]):
        if f["path"] in st["done"]:
            continue
        if shutil.disk_usage(a.out).free < a.min_free_gb * 1e9:
            raise SystemExit(f"less than {a.min_free_gb} GB free, stopping before {f['path']}")
        tmp, h = a.out / "part.parquet", hashlib.sha256()
        with urllib.request.urlopen(f"{HF}/datasets/{a.dataset}/resolve/{st['rev']}/{f['path']}", timeout=120) as r, \
                tmp.open("wb") as w:
            while b := r.read(1 << 20):
                h.update(b)
                w.write(b)
        if h.hexdigest() != f["lfs"]["oid"]:
            raise SystemExit(f"checksum mismatch: {f['path']}")
        kept = 0
        with pack.open("ab") as pb, index.open("a", encoding="utf-8") as ix:
            pb.truncate(st["bin"]), ix.truncate(st["idx"])  # drop a half-written earlier attempt
            pb.seek(0, 2), ix.seek(0, 2)
            for batch in pq.ParquetFile(tmp).iter_batches(256, columns=["client_id", "sentence", "audio"]):
                for row in batch.to_pylist():
                    if row["client_id"] not in spk:
                        continue
                    if norm(row["sentence"]) in held:
                        st["held_out"] += 1
                        continue
                    data = row["audio"]["bytes"]
                    ix.write(json.dumps({"off": pb.tell(), "len": len(data), "spk": spk[row["client_id"]],
                                         "text": row["sentence"]}, ensure_ascii=False) + "\n")
                    pb.write(data)
                    kept += 1
            pb.flush(), ix.flush()
            st["bin"], st["idx"] = pb.tell(), index.stat().st_size
        tmp.unlink()
        st["done"][f["path"]] = {"sha256": h.hexdigest(), "kept": kept}
        state.write_text(json.dumps(st, indent=1))
        print(f["path"], "kept", kept, "pack MB", st["bin"] >> 20, flush=True)
    print("COMPLETE", sum(x["kept"] for x in st["done"].values()), "clips,", st["held_out"], "held out", flush=True)


if __name__ == "__main__":
    main()
