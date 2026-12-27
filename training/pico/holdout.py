"""Keep test sentences out of training: relabel every clip that shares a run of words with one.

    uv run --project training/pico python training/pico/holdout.py SET TEST.jsonl [--run 4] [--write]

Fetching skips clips whose whole sentence is in the test. That misses a book which contains the same
sentences cut at other places. Here a clip whose text shares RUN words in a row with a test sentence (or
holds all of a shorter one) gets split "held" in SET/rows.jsonl, which train.py never picks. Offsets and
row order stay, so audio, pitch and dur.jsonl remain valid. Without --write it only counts.
"""

import argparse
import collections
import json
import os
import re
import unicodedata
from pathlib import Path


def words(text):
    text = "".join(c for c in unicodedata.normalize("NFD", text.lower()) if not unicodedata.combining(c))
    return re.findall(r"\w+", text.replace("ς", "σ"))


def runs(x, n):
    return {tuple(x[i:i + n]) for i in range(len(x) - n + 1)}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("set", type=Path)
    ap.add_argument("test", type=Path)
    ap.add_argument("--run", type=int, default=4)
    ap.add_argument("--write", action="store_true")
    a = ap.parse_args()
    test = [words(json.loads(x)["text"]) for x in a.test.open(encoding="utf-8")]
    seen = {n: set().union(*(runs(t, n) for t in test if min(len(t), a.run) == n)) for n in range(1, a.run + 1)}
    f = a.set / "rows.jsonl"
    rows = [json.loads(x) for x in f.open(encoding="utf-8")]
    new, total = collections.Counter(), collections.Counter()
    for r in rows:
        x = words(r["text"])
        total[r["split"]] += 1
        if r["split"] != "held" and any(s and runs(x, n) & s for n, s in seen.items()):
            new[r["spk"]] += 1
            r["split"] = "held"
    print(f"{a.set}: {len(rows)} clips {dict(total)}, {sum(new.values())} newly held out {new.most_common(5)}")
    if a.write and new:
        tmp = f.with_suffix(".new")
        tmp.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
        os.replace(tmp, f)


if __name__ == "__main__":
    main()
