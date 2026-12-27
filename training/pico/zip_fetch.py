#!/usr/bin/env python3
"""Pull the wanted recordings out of remote zip files into a cv_fetch-style pack.

Reads members through HTTP ranges, so no archive is ever stored: each clip
becomes 24 kHz mono FLAC as it arrives. Each member's zip CRC is checked. Resumable.

    uv run --project training/pico python training/pico/zip_fetch.py OUT NAME=URL#WAV_DIR#TXT_DIR ... [--limit N]

OUT/clips.bin   flac files back to back
OUT/index.jsonl one row per clip: off, len, spk, text, name
"""
import argparse
import io
import json
import shutil
import threading
import time
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import soundfile as sf
import soxr


class Remote(io.RawIOBase):
    """A read-only file over HTTP ranges."""

    def __init__(self, url):
        self.url, self.pos = url, 0
        with self._get(0, 0) as r:
            self.size = int(r.headers["Content-Range"].split("/")[1])

    def _get(self, a, b):
        return urllib.request.urlopen(urllib.request.Request(self.url, headers={"Range": f"bytes={a}-{b}"}), timeout=60)

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, off, whence=0):
        self.pos = (0, self.pos, self.size)[whence] + off
        return self.pos

    def readinto(self, buf):
        end = min(self.size, self.pos + len(buf))
        if self.pos >= end:
            return 0
        for attempt in range(6):
            try:
                with self._get(self.pos, end - 1) as r:
                    if r.status != 206:
                        raise OSError("server ignored the byte range")
                    data = r.read()
                if len(data) == end - self.pos:
                    break
            except OSError:
                if attempt == 5:
                    raise
            time.sleep(5 * 2 ** attempt)
        else:
            raise OSError("short reads")
        buf[: len(data)] = data
        self.pos = end
        return len(data)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out", type=Path)
    ap.add_argument("sources", nargs="+")
    ap.add_argument("--limit", type=int, default=10**9, help="clips per source, for a trial run")
    ap.add_argument("--min-free-gb", type=float, default=20)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    pack, index = a.out / "clips.bin", a.out / "index.jsonl"
    whole = [x for x in (index.read_text().splitlines(True) if index.exists() else []) if x.endswith("\n")]
    rows = [json.loads(x) for x in whole]
    index.write_text("".join(whole))
    pack.touch()
    with pack.open("r+b") as f:  # drop a half-written clip from an earlier attempt
        f.truncate(rows[-1]["off"] + rows[-1]["len"] if rows else 0)
    done, lock = {(r["spk"], r["name"]) for r in rows}, threading.Lock()

    def pull(source):
        spk, rest = source.split("=", 1)
        url, wavs, txts = rest.split("#")
        z = zipfile.ZipFile(io.BufferedReader(Remote(url), 8 << 20))
        small = zipfile.ZipFile(io.BufferedReader(Remote(url), 1 << 18))  # its own buffer, for the texts
        texts = {Path(i.filename).stem: small.read(i).decode("latin1").strip()
                 for i in sorted(small.infolist(), key=lambda i: i.header_offset) if i.filename.startswith(txts + "/") and i.filename.endswith(".txt")}
        wanted = [i for i in sorted(z.infolist(), key=lambda i: i.header_offset)
                  if i.filename.startswith(wavs + "/") and i.filename.endswith(".wav")][: a.limit]
        n = missing = 0
        for i in wanted:
            name = Path(i.filename).stem
            if (spk, name) in done:
                continue
            if not texts.get(name):
                missing += 1
                continue
            x, sr = sf.read(io.BytesIO(z.read(i)), dtype="float32", always_2d=True)
            b = io.BytesIO()
            sf.write(b, soxr.resample(x[:, 0], sr, 24000), 24000, format="FLAC", subtype="PCM_16")
            data = b.getvalue()
            with lock:
                if n % 500 == 0:
                    print(spk, n, "/", len(wanted), flush=True)
                    if shutil.disk_usage(a.out).free < a.min_free_gb * 1e9:
                        raise SystemExit(f"less than {a.min_free_gb} GB free")
                off = fb.seek(0, 2)
                fb.write(data)
                fb.flush()
                fi.write(json.dumps({"off": off, "len": len(data), "spk": spk, "text": texts[name], "name": name}, ensure_ascii=False) + "\n")
                fi.flush()
            n += 1
        return spk, n, missing

    with pack.open("ab") as fb, index.open("a", encoding="utf-8") as fi, ThreadPoolExecutor(len(a.sources)) as ex:
        for spk, n, missing in ex.map(pull, a.sources):
            print(spk, "added", n, "without text", missing, flush=True)
    print("COMPLETE", pack.stat().st_size >> 20, "MB", flush=True)


if __name__ == "__main__":
    main()
