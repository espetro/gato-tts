#!/usr/bin/env python3
"""Turn a one-speaker corpus (a tar.gz of wav files plus an id/transcript table) into a pack.

    uv run --project training/pico python training/pico/archive_fetch.py DATASET OUT --rev COMMIT --archive wavs.tar.gz \
        --table transcripts.tsv --speaker NAME

Downloads the archive (resumable), checks its SHA-256, stores every clip as
24 kHz mono FLAC in the clips.bin and index.jsonl layout of cv_fetch.py, then
deletes the archive.
"""
import argparse
import csv
import hashlib
import io
import json
import shutil
import subprocess
import tarfile
import urllib.request
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import soundfile as sf
import soxr

from cv_fetch import HF

SR = 24000


def flac(data: bytes) -> bytes:
    x, sr = sf.read(io.BytesIO(data), dtype="float32", always_2d=True)
    out = io.BytesIO()
    sf.write(out, soxr.resample(x.mean(1), sr, SR).clip(-1, 1), SR, format="FLAC", subtype="PCM_16")
    return out.getvalue()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset")
    ap.add_argument("out", type=Path)
    ap.add_argument("--rev", required=True, help="full commit")
    ap.add_argument("--archive", required=True)
    ap.add_argument("--table", required=True, help="TSV with 'id' and 'transcript'")
    ap.add_argument("--speaker", required=True)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--min-free-gb", type=float, default=20)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    if (a.out / "state.json").exists():
        raise SystemExit("already complete")
    base = f"{HF}/datasets/{a.dataset}/resolve/{a.rev}"
    tree = json.load(urllib.request.urlopen(f"{HF}/api/datasets/{a.dataset}/tree/{a.rev}", timeout=60))
    f = next(x for x in tree if x["path"] == a.archive)
    if shutil.disk_usage(a.out).free < f["size"] * 1.7 + a.min_free_gb * 1e9:
        raise SystemExit("not enough free space")
    with urllib.request.urlopen(f"{base}/{a.table}", timeout=120) as r:
        text = {x["id"]: x["transcript"] for x in csv.DictReader(
            r.read().decode("utf-8").splitlines(), delimiter="\t", quoting=csv.QUOTE_NONE)}
    tmp = a.out / "part.tar.gz"
    subprocess.run(["curl", "-fsSL", "--retry", "20", "--retry-all-errors", "-C", "-", "-o", str(tmp),
                    f"{base}/{a.archive}"], check=True)
    with tmp.open("rb") as r:
        sha = hashlib.file_digest(r, "sha256").hexdigest()
    if sha != f["lfs"]["oid"]:
        raise SystemExit(f"checksum mismatch, delete {tmp} and retry")
    print("checksum verified", flush=True)
    kept, missing, queue = 0, 0, deque()
    with (a.out / "clips.bin").open("wb") as pb, (a.out / "index.jsonl").open("w", encoding="utf-8") as ix, \
            tarfile.open(tmp, "r|gz") as tar, ThreadPoolExecutor(a.workers) as ex:
        def drain(limit: int) -> None:
            nonlocal kept
            while len(queue) > limit:
                name, job = queue.popleft()
                data = job.result()
                ix.write(json.dumps({"off": pb.tell(), "len": len(data), "spk": a.speaker, "id": name,
                                     "text": text[name]}, ensure_ascii=False) + "\n")
                pb.write(data)
                kept += 1
                if kept % 4000 == 0:
                    print(kept, "clips, pack MB", pb.tell() >> 20, flush=True)
        for m in tar:
            name = Path(m.name).stem
            if not m.isfile() or not m.name.endswith(".wav") or Path(m.name).name.startswith("._"):
                continue
            if name not in text:
                missing += 1
                continue
            queue.append((name, ex.submit(flac, tar.extractfile(m).read())))
            drain(a.workers * 4)
        drain(0)
    (a.out / "state.json").write_text(json.dumps({"dataset": a.dataset, "rev": a.rev, "archive": a.archive,
                                                  "sha256": sha, "kept": kept, "without_text": missing}, indent=1))
    tmp.unlink()
    print("COMPLETE", kept, "clips,", missing, "without text,", len(text) - kept, "texts without audio", flush=True)


if __name__ == "__main__":
    main()
