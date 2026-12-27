#!/usr/bin/env python3
"""Keep chosen speakers of a Common Voice copy stored as one tar per part (fsicoli/common_voice_17_0).

Reads each tar as a stream and writes only the wanted clips, so no archive
touches the disk. Resumable per tar; a tar whose checksum is wrong is not kept.

    uv run --project training/pico python training/pico/tar_fetch.py LANG OUT --rev COMMIT --speakers speakers.json --exclude heldout.jsonl

Writes the same clips.bin and index.jsonl as cv_fetch.py. With --test-out DIR it
also saves the held-out recordings there, as mp3 files named in heldout.jsonl.
"""
import argparse
import csv
import hashlib
import json
import shutil
import tarfile
import urllib.request
from pathlib import Path

from cv_fetch import HF, norm


class Hashed:
    """A read-only stream that remembers the checksum of what went through."""

    def __init__(self, raw):
        self.raw, self.sha = raw, hashlib.sha256()

    def read(self, n=-1):
        b = self.raw.read(n)
        self.sha.update(b)
        return b


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("lang")
    ap.add_argument("out", type=Path)
    ap.add_argument("--dataset", default="fsicoli/common_voice_17_0")
    ap.add_argument("--rev", required=True)
    ap.add_argument("--speakers", type=Path, required=True, help="JSON object: client_id -> short name")
    ap.add_argument("--exclude", type=Path, required=True, help="JSONL with held-out 'text' and 'path' values")
    ap.add_argument("--test-out", type=Path)
    ap.add_argument("--splits", nargs="+", default=["train", "dev", "test"])
    ap.add_argument("--min-free-gb", type=float, default=20)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    csv.field_size_limit(10**9)
    spk = json.loads(a.speakers.read_text())
    held = [json.loads(x) for x in a.exclude.read_text().splitlines() if x.strip()]
    texts, paths = {norm(x["text"]) for x in held}, {x["path"] for x in held}
    if a.test_out:
        a.test_out.mkdir(parents=True, exist_ok=True)
    state = a.out / "state.json"
    st = json.loads(state.read_text()) if state.exists() else {
        "dataset": a.dataset, "rev": a.rev, "lang": a.lang, "done": {}, "bin": 0, "idx": 0}
    if (st["rev"], st["lang"]) != (a.rev, a.lang):
        raise SystemExit("OUT already holds another language or revision")
    base = f"{HF}/datasets/{a.dataset}/resolve/{a.rev}"
    pack, index = a.out / "clips.bin", a.out / "index.jsonl"
    for split in a.splits:
        with urllib.request.urlopen(f"{base}/transcript/{a.lang}/{split}.tsv", timeout=120) as r:
            lines = r.read().decode("utf-8").split("\n")
        want = {x["path"]: x for x in csv.DictReader(lines, delimiter="\t", quoting=csv.QUOTE_NONE)
                if x["client_id"] in spk and norm(x["sentence"]) not in texts}
        tree = json.load(urllib.request.urlopen(
            f"{HF}/api/datasets/{a.dataset}/tree/{a.rev}/audio/{a.lang}/{split}", timeout=60))
        for f in tree:
            if f["path"] in st["done"]:
                continue
            if shutil.disk_usage(a.out).free < a.min_free_gb * 1e9:
                raise SystemExit(f"less than {a.min_free_gb} GB free, stopping before {f['path']}")
            kept = 0
            with urllib.request.urlopen(f"{base}/{f['path']}", timeout=120) as r, \
                    pack.open("ab") as pb, index.open("a", encoding="utf-8") as ix:
                pb.truncate(st["bin"]), ix.truncate(st["idx"])  # drop a half-written earlier attempt
                pb.seek(0, 2), ix.seek(0, 2)
                src = Hashed(r)
                with tarfile.open(fileobj=src, mode="r|") as tar:
                    for m in tar:
                        name = Path(m.name).name
                        if a.test_out and name in paths and m.isfile():
                            (a.test_out / name).write_bytes(tar.extractfile(m).read())
                        if name not in want or not m.isfile():
                            continue
                        data, row = tar.extractfile(m).read(), want[name]
                        ix.write(json.dumps({"off": pb.tell(), "len": len(data), "spk": spk[row["client_id"]],
                                             "text": row["sentence"]}, ensure_ascii=False) + "\n")
                        pb.write(data)
                        kept += 1
                while src.read(1 << 20):  # padding after the last member
                    pass
                pb.flush(), ix.flush()
                end = pb.tell(), index.stat().st_size
            if src.sha.hexdigest() != f["lfs"]["oid"]:
                raise SystemExit(f"checksum mismatch: {f['path']}")
            st["bin"], st["idx"] = end
            st["done"][f["path"]] = {"sha256": f["lfs"]["oid"], "kept": kept}
            state.write_text(json.dumps(st, indent=1))
            print(f["path"], "kept", kept, "pack MB", st["bin"] >> 20, flush=True)
    print("COMPLETE", sum(x["kept"] for x in st["done"].values()), "clips", flush=True)


if __name__ == "__main__":
    main()
