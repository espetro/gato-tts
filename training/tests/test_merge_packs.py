"""Clips from every source must still be readable at their new place."""
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "ops" / "pico"))
from merge_packs import merge  # noqa: E402


def pack(d, clips):
    d.mkdir()
    off = 0
    with (d / "clips.bin").open("wb") as fc, (d / "index.jsonl").open("w") as fi, (d / "stats.jsonl").open("w") as fs:
        for i, c in enumerate(clips):
            fc.write(c)
            fi.write(json.dumps({"off": off, "len": len(c), "text": c.decode()}) + "\n")
            fs.write(json.dumps({"i": i, "text": c.decode()}) + "\n")
            off += len(c)
    return d


def test_merge(tmp_path):
    a, b, out = pack(tmp_path / "a", [b"one", b"three"]), pack(tmp_path / "b", [b"seven", b"x"]), tmp_path / "out"
    assert merge(out, [a, b]) == 4
    data = (out / "clips.bin").read_bytes()
    idx = [json.loads(x) for x in (out / "index.jsonl").open()]
    for s in map(json.loads, (out / "stats.jsonl").open()):
        r = idx[s["i"]]
        assert data[r["off"]:r["off"] + r["len"]].decode() == r["text"] == s["text"]


def test_refuses_unmeasured_pack(tmp_path):
    a = pack(tmp_path / "a", [b"one", b"two"])
    (a / "stats.jsonl").write_text('{"i": 0}\n')
    with pytest.raises(SystemExit):
        merge(tmp_path / "out", [a])
