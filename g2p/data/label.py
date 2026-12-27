"""Teaches a smaller Arabic net with a larger one: adds plain sentences, vowelled by the larger net, to the training table.

python data/label.py <folder with the larger net.json, net.bin and sample.tsv> <table.tsv> <plain sentences.txt> <out.tsv>

The net of 224 units that taught packs/ar is in git history, before the commit that added this file. Then train with
training/tag.py --start on a net that learned the table alone. Needs torch.
"""
import json, re, sys, zlib
import numpy as np, torch
from torch import nn
pack, table, plain, out = sys.argv[1:]
s = json.load(open(pack + "/net.json")); b = open(pack + "/net.bin", "rb").read(); at = 0
E, H, N = s["embed"], s["hidden"], len(s["letters"]) + 1
def small(r, c):
    global at
    a = np.frombuffer(b, np.uint8, r * (c + 4), at).reshape(r, c + 4); at += r * (c + 4)
    return torch.tensor(a[:, :4].copy().view("<f4") * a[:, 4:].copy().view(np.int8), dtype=torch.float32)
def full(n):
    global at
    a = np.frombuffer(b, "<f4", n, at).copy(); at += 4 * n
    return torch.tensor(a)
emb, gru = nn.Embedding(N, E), nn.GRU(E, H, s["layers"], batch_first=True, bidirectional=True); lin = nn.Linear(2 * H, len(s["labels"]))
with torch.no_grad():
    emb.weight.copy_(small(N, E))
    for l in range(s["layers"]):
        for side in ("", "_reverse"):
            i = E if l == 0 else 2 * H
            for n, v in (("weight_ih", small(3 * H, i)), ("weight_hh", small(3 * H, H)), ("bias_ih", full(3 * H)), ("bias_hh", full(3 * H))):
                getattr(gru, f"{n}_l{l}{side}").copy_(v)
    lin.weight.copy_(small(len(s["labels"]), 2 * H)); lin.bias.copy_(full(len(s["labels"])))
assert at == len(b), (at, len(b))
num = {c: i + 1 for i, c in enumerate(s["letters"])}; names = [l or "-" for l in s["labels"]]
torch.set_num_threads(4)
def say(ws):
    x = torch.full((len(ws), max(map(len, ws)) + 2), num[" "])
    for i, w in enumerate(ws): x[i, 1:len(w) + 1] = torch.tensor([num.get(c, 0) for c in w])
    with torch.no_grad(): y = lin(gru(emb(x))[0]).argmax(-1)
    return [[names[k] for k in y[i, 1:len(w) + 1].tolist()] for i, w in enumerate(ws)]
rows = [l.rstrip("\n").split("\t") for l in open(pack + "/sample.tsv", encoding="utf8")]
same = sum(say([w])[0] == [x or "-" for x in l.split(" ")] for w, l in rows)
print("repeats the stored answers:", same, "of", len(rows)); assert same >= len(rows) - 2
old = open(table, encoding="utf8").read().rstrip("\n").split("\n"); have = {l.split("\t")[0].strip() for l in old}
new, held = [], 0
for l in open(plain, encoding="utf8"):
    for w in re.split(r"[.!?؟،؛:,\n]+", re.sub("[\u064b-\u0652\u0670ـ]", "", l)):
        w = " ".join(w.split())
        if not 8 <= len(w) <= 400 or any(c not in num for c in w) or w in have: continue
        have.add(w)
        if zlib.crc32(w.encode()) % 10000 < 100: held += 1; continue
        new.append(w)
new.sort(key=len); add = []
for i in range(0, len(new), 128): add += [w + "\t" + " ".join(l) for w, l in zip(new[i:i + 128], say(new[i:i + 128]))]
open(out, "w", encoding="utf8").write("\n".join(old + add) + "\n")
print(len(old), "rows before,", len(add), "added,", held, "left out as held")
