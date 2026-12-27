#!/usr/bin/env python3
"""Cut audiobook chapters into sentence clips, using our own aligner and the book text.

    uv run --project training/pico python training/pico/book_cut.py LANG BOOK.json TEXT_DIR ALIGNER.pt OUT

BOOK.json (see books/): {"item": archive.org id, "text": file in TEXT_DIR, "text_sha256": ...,
    "speaker": name ending in f or m, "chapters": [[mp3 name, first line, last line], ...]}
Lines count from 1 and both are included.
Writes OUT/clips.bin and OUT/index.jsonl like cv_fetch.py. A chapter is lined up
with its text in one pass; speech before and after the text (the LibriVox
announcement) is left out. A clip starts and ends in a pause, and is kept only if
every half second of it fits its text better than other text from the same chapter.
"""
import argparse
import hashlib
import io
import json
import re
import subprocess
import sys
import tempfile
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import numba  # noqa: E402
import numpy as np  # noqa: E402
import phonemes  # noqa: E402
import pico  # noqa: E402
import torch  # noqa: E402
from align import Aligner  # noqa: E402

SR, FRAME = pico.SR, pico.FRAME
WIN, EDGE = 400, 40  # audio encoder window and discarded edge, in 25 ms frames
MIN_PAUSE, MAX_CLIP, MIN_CLIP = 0.16, 9.5, 1.4  # seconds


def phrases(text):
    """-> [(phrase, ends a sentence)], split after punctuation."""
    out = []
    for par in re.split(r"\n\s*\n", text):
        par = re.sub(r"[_*\[\]]", "", re.sub(r"\s+", " ", par)).strip()
        par = re.sub(r"(?<=\w)-\s+(?=\w)", "", par)  # a word broken at the end of a line
        parts = [p.strip(" -") for p in re.split(r"(?<=[.!?;·:,…»])\s+|\s*(?:--|[—–])\s*|(?:^|\s)-\s*", par) if re.search(r"\w", p)]
        out += [(p, bool(re.search(r"[.!?;·…:]»?$", p)) or k == len(parts) - 1) for k, p in enumerate(parts)]
    return out


def tokenise(lang, text):
    """-> token ids of the chapter, phrase number of every token, phrases, usable flags."""
    ph, tok, owner, ok = phrases(text), [], [], []
    bounds, cur = [], []
    for k, (p, last) in enumerate(ph):
        ipa = phonemes.LANGS[lang](p)
        ok.append(not re.search(r"\d", p) and not phonemes.unknown(ipa, pico.VOCAB))
        cur.append((k, [t for t in phonemes.tokens(ipa, pico.VOCAB)[1:-2]]))
        if last or sum(len(t) for _, t in cur) > 350:
            s, o = [0], [cur[0][0]]
            for n, (k2, t) in enumerate(cur):
                s += ([pico.VOCAB[" "]] if n else []) + t
                o += [k2] * (len(t) + (1 if n else 0))
            s, o = s + [10, 0], o + [cur[-1][0]] * 2
            bounds.append((len(tok), len(tok) + len(s)))
            tok, owner, cur = tok + s, owner + o, []
    return tok, np.array(owner), ph, ok, bounds


@torch.no_grad()
def embed(net, x, tok, bounds):
    """Encode windows of audio and single sentences, as the aligner saw them in training."""
    fr = x[: len(x) // 480 * 480].reshape(-1, 480)
    e = (fr ** 2).mean(1)
    x = x * (0.1 / np.sqrt(e[e > np.percentile(e, 95) * 1e-3].mean() + 1e-9))
    mel, F = pico.Mel(), len(x) // FRAME
    a = np.zeros((F, 96), "float32")
    starts = list(range(0, max(1, F - 2 * EDGE), WIN - 2 * EDGE))
    for k in range(0, len(starts), 16):
        seg = [np.pad(x[s * FRAME:(s + WIN) * FRAME], (0, max(0, (s + WIN) * FRAME - len(x)))) for s in starts[k:k + 16]]
        m = mel(torch.from_numpy(np.stack(seg)))
        m = (m - m.mean(2, keepdim=True)).reshape(len(seg), 80, -1, 2).permute(0, 1, 3, 2).reshape(len(seg), 160, -1)
        h = net.i(m)
        for b in net.a:
            h = b(h, 1.0)
        h = net.a_out(h).transpose(1, 2).numpy()
        for s, y in zip(starts[k:k + 16], h):
            lo, hi = (0 if s == 0 else EDGE), min(WIN, F - s)
            a[s + lo:s + hi] = y[lo:hi]
    t = np.zeros((len(tok), 96), "float32")
    order = sorted(bounds, key=lambda b: b[1] - b[0])
    for k in range(0, len(order), 32):
        part = order[k:k + 32]
        n = torch.tensor([hi - lo for lo, hi in part])
        ids = torch.zeros(len(part), int(n.max()), dtype=torch.long)
        for i, (lo, hi) in enumerate(part):
            ids[i, : hi - lo] = torch.tensor(tok[lo:hi])
        m = ~pico.mask(n, ids.shape[1])[:, None]
        h = net.emb(ids).transpose(1, 2) * m
        for b in net.t:
            h = b(h, m)
        for (lo, hi), y in zip(part, net.t_out(h).transpose(1, 2).numpy()):
            t[lo:hi] = y[: hi - lo]
    return a, t


@numba.njit(cache=True)
def _step(q, s, lo, T, back, f0, ends):
    """Advance the search over one block of frames; q covers tokens lo..lo+len(q)."""
    n = len(q)
    for f in range(s.shape[0]):
        diag = -np.inf if lo else 0.0  # token 0 may start at any frame at no cost
        for j in range(n):
            stay = q[j]
            if diag > stay:
                back[f0 + f, j >> 3] |= 1 << (j & 7)
                best = diag
            else:
                best = stay
            diag, q[j] = stay, best + s[f, j]
        if lo + n == T:
            ends[f0 + f] = q[n - 1]


def search(a, t, g, half=2000, block=40):
    """Best path of all tokens through a stretch of the audio. -> first frame of every token, and the end."""
    F, T = len(a), len(t)
    width, tt = min(T, 2 * half), (t ** 2).sum(1)
    back, los = np.zeros((F, width // 8 + 1), np.uint8), np.zeros(F, np.int64)
    ends, q, lo = np.full(F, -np.inf), np.full(width, -np.inf), 0
    for f in range(0, F, block):
        best = lo + int(np.argmax(q)) if np.isfinite(q).any() else 0
        new = min(max(lo, best - half), T - width)
        if new > lo:
            q, lo = np.concatenate([q[new - lo:], np.full(new - lo, -np.inf)]), new
        x = a[f:f + block]
        s = -((x ** 2).sum(1, keepdims=True) + tt[lo:lo + width] - 2 * x @ t[lo:lo + width].T) / 24 - g[f:f + block, None]
        los[f:f + block] = lo
        _step(q, s, lo, T, back, f, ends)
    f = int(np.argmax(ends))
    if not np.isfinite(ends[f]):
        raise ValueError("the text does not fit into the recording")
    start, stop, j = np.zeros(T, np.int64), f + 1, T - 1
    while f >= 0:
        k = j - los[f]
        if back[f, k >> 3] >> (k & 7) & 1:
            start[j] = f
            if j == 0:
                break
            j -= 1
        f -= 1
    return start, stop


@np.errstate(all="ignore")  # numpy on macOS raises false alarms in matrix products
def cut(x, lang, text, net):
    """-> [(first sample, end sample, text, fit)] and a summary."""
    tok, owner, ph, ok, bounds = tokenise(lang, text)
    a, t = (y.astype("float64") for y in embed(net, x, tok, bounds))
    rng = np.random.default_rng(0)
    r = t[rng.choice(len(t), min(600, len(t)), replace=False)]
    g = np.empty(len(a), "float32")  # what other text of this chapter scores at each frame
    for f in range(0, len(a), 4000):
        y = a[f:f + 4000]
        g[f:f + 4000] = np.quantile(-((y ** 2).sum(1, keepdims=True) + (r ** 2).sum(1) - 2 * y @ r.T) / 24, 0.9, axis=1)
    start, stop = search(a, t, g)
    edge = np.append(start, stop)
    at = np.repeat(np.arange(len(tok)), np.diff(edge))
    y = a[start[0]:stop]
    fit = -((y - t[at]) ** 2).sum(1) / 24 - g[start[0]:stop]
    # pauses: 10 ms frames well below the speech level
    h = SR // 100
    e = 10 * np.log10((x[: len(x) // h * h].reshape(-1, h) ** 2).mean(1) + 1e-10)
    quiet = e < np.percentile(e, 95) - 28
    first = np.array([np.searchsorted(owner, k) for k in range(len(ph) + 1)])

    def pause(k):
        """Longest quiet stretch around the start of phrase k -> (length in s, middle sample)."""
        c = edge[first[k]] * FRAME // h
        lo = max(0, (edge[first[k] - 3] if k else edge[1] - 24) * FRAME // h - 15)
        hi = min(len(quiet), (edge[min(len(tok), first[k] + 2)] * FRAME // h if k < len(ph) else c) + 15)
        best, run = (0, c), 0
        for i in range(lo, hi):
            run = run + 1 if quiet[i] else 0
            best = max(best, (run, i + 1 - run / 2))
        return best[0] / 100, int(best[1] * h)

    ps = [pause(k) for k in range(len(ph) + 1)]
    clips, k = [], 0
    while k < len(ph):
        if ps[k][0] < MIN_PAUSE:
            k += 1
            continue
        ends = []
        for n in range(k + 1, len(ph) + 1):
            if (ps[n][1] - ps[k][1]) / SR > MAX_CLIP:
                break
            if ps[n][0] >= MIN_PAUSE:
                ends.append((ph[n - 1][1], n))
        if not ends:
            k += 1
            continue
        whole = [n for s, n in ends if s and (ps[n][1] - ps[k][1]) / SR >= MIN_CLIP]
        n = whole[0] if whole else ends[-1][1]
        lo, hi = ps[k][1], ps[n][1]
        i0, i1 = max(0, lo // FRAME - start[0]), min(len(fit), hi // FRAME - start[0])
        if all(ok[k:n]) and (hi - lo) / SR >= MIN_CLIP and i1 > i0:
            clips.append((lo, hi, " ".join(p for p, _ in ph[k:n]), float(fit[i0:i1].mean()),
                          min(float(fit[i:i + 20].mean()) for i in range(i0, max(i0 + 1, i1 - 19), 5))))
        k = n
    return clips, {"text_from_s": float(start[0] / 40), "text_to_s": float(stop / 40), "of_s": round(len(x) / SR, 1)}


def main():
    import soundfile as sf
    ap = argparse.ArgumentParser()
    ap.add_argument("lang", choices=sorted(phonemes.LANGS))
    ap.add_argument("book", type=Path)
    ap.add_argument("texts", type=Path)
    ap.add_argument("aligner", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--min-fit", type=float, default=6.0, help="mean fit of a clip")
    ap.add_argument("--min-worst", type=float, default=0.0, help="fit of its worst half second")
    ap.add_argument("--chapters", type=int, default=10 ** 6, help="only the first N")
    a = ap.parse_args()
    torch.set_num_threads(4)
    a.out.mkdir(parents=True, exist_ok=True)
    book = json.loads(a.book.read_text())
    raw = (a.texts / book["text"]).read_bytes()
    if hashlib.sha256(raw).hexdigest() != book["text_sha256"]:
        raise SystemExit("the text differs from the one the line numbers were taken from")
    lines = raw.decode("utf-8-sig").splitlines()
    net = Aligner().eval()
    net.load_state_dict(torch.load(a.aligner, map_location="cpu", weights_only=True))
    url = f"https://archive.org/metadata/{book['item']}"
    sha = {f["name"]: f["sha1"] for f in json.load(urllib.request.urlopen(url, timeout=60))["files"] if "sha1" in f}
    kept = sec = 0
    with (a.out / "clips.bin").open("wb") as pb, (a.out / "index.jsonl").open("w", encoding="utf-8") as ix:
        for name, lo, hi in book["chapters"][: a.chapters]:
            with tempfile.NamedTemporaryFile(dir=a.out, suffix=".mp3") as tmp:
                subprocess.run(["curl", "-fsSL", "--retry", "8", "--retry-all-errors", "-o", tmp.name,
                                f"https://archive.org/download/{book['item']}/{name}"], check=True)
                if hashlib.sha1(Path(tmp.name).read_bytes()).hexdigest() != sha[name]:
                    raise SystemExit(f"checksum mismatch: {name}")
                raw = subprocess.run(["ffmpeg", "-v", "error", "-i", tmp.name, "-f", "f32le", "-ac", "1", "-ar", str(SR), "-"],
                                     check=True, capture_output=True).stdout
            x = np.frombuffer(raw, "<f4")
            clips, info = cut(x, a.lang, "\n".join(lines[lo - 1:hi]), net)
            good = [c for c in clips if c[3] >= a.min_fit and c[4] >= a.min_worst]
            for c0, c1, text, fit, worst in good:
                b = io.BytesIO()
                sf.write(b, x[c0:c1].clip(-1, 1), SR, format="FLAC", subtype="PCM_16")
                data = b.getvalue()
                ix.write(json.dumps({"off": pb.tell(), "len": len(data), "spk": book["speaker"], "id": f"{Path(name).stem}:{c0}",
                                     "text": text, "fit": round(fit, 3), "worst": round(worst, 3)}, ensure_ascii=False) + "\n")
                pb.write(data)
                kept, sec = kept + 1, sec + (c1 - c0) / SR
            print(name, info, f"clips {len(good)}/{len(clips)}, total {sec / 3600:.2f} h", flush=True)
    (a.out / "state.json").write_text(json.dumps({"book": book, "kept": kept, "hours": round(sec / 3600, 2)}, ensure_ascii=False, indent=1))
    print("COMPLETE", kept, "clips", f"{sec / 3600:.2f} h", flush=True)


if __name__ == "__main__":
    main()
