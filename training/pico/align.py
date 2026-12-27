#!/usr/bin/env python3
"""Learn which phoneme is spoken when, from our own data only, then write durations.

A small text encoder and a small audio encoder are trained so that the total
probability of all left-to-right alignments is high (forward-sum loss, as in
RAD-TTS). Sentences spoken by Pico have exact durations, and add a direct loss
that teaches Kitten's timing habits. One Pico voice is never trained on and
measures the boundary error.

    uv run --project training/pico python training/pico/align.py SET REPLAY [--steps 1200]
Writes SET/dur.jsonl (one list of 25 ms frame counts per row) and SET/aligner.pt.
"""
import argparse
import json
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import numba  # noqa: E402
import numpy as np  # noqa: E402
import pico  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from scipy.special import gammaln as lg  # noqa: E402

HELD_OUT_VOICE = "mateo"


class Conv(torch.nn.Module):
    def __init__(self, c, k, d=1):
        super().__init__()
        self.n, self.c = torch.nn.GroupNorm(1, c), torch.nn.Conv1d(c, c, k, padding=d * (k // 2), dilation=d)

    def forward(self, x, m):
        return (x + F.dropout(F.gelu(self.c(self.n(x) * m)), 0.1, self.training)) * m


class Aligner(torch.nn.Module):
    def __init__(self, c=192):
        super().__init__()
        self.emb = torch.nn.Embedding(178, c)
        self.t = torch.nn.ModuleList(Conv(c, 5) for _ in range(3))
        self.i = torch.nn.Conv1d(160, c, 1)
        self.a = torch.nn.ModuleList(Conv(c, 5, d) for d in (1, 2, 1, 1))
        self.t_out, self.a_out = torch.nn.Conv1d(c, 96, 1), torch.nn.Conv1d(c, 96, 1)

    def forward(self, tok, tl, mel, ml):
        """-> log p(token | frame), [B, F, T]"""
        tm, am = ~pico.mask(tl, tok.shape[1])[:, None], ~pico.mask(ml, mel.shape[2])[:, None]
        t, x = self.emb(tok).transpose(1, 2) * tm, self.i(mel) * am
        for b in self.t:
            t = b(t, tm)
        for b in self.a:
            x = b(x, am)
        t, x = self.t_out(t), self.a_out(x).transpose(1, 2)
        s = -((x ** 2).sum(2, keepdim=True) + (t ** 2).sum(1)[:, None] - 2 * x @ t) / 24
        return s.masked_fill(~tm.expand(-1, s.shape[1], -1), -1e4)


def prior(f, t, w=1.0):
    """Beta-binomial diagonal prior, [F, T]."""
    k, a = np.arange(t), w * np.arange(1, f + 1)[:, None]
    b, n = w * (f + 1 - np.arange(1, f + 1))[:, None], t - 1
    return (lg(n + 1.0) - lg(k + 1.0) - lg(n - k + 1.0) + lg(k + a) + lg(n - k + b) - lg(n + a + b)
            + lg(a + b) - lg(a) - lg(b)).astype("float32")


@numba.njit(cache=True)
def best_path(lp):
    """Best monotonic path giving every token at least one frame; returns durations."""
    f, t = lp.shape
    q = np.full((f, t), -np.inf, np.float32)
    q[0, 0] = lp[0, 0]
    for i in range(1, f):
        for j in range(max(0, t - (f - i)), min(t, i + 1)):
            stay, move = q[i - 1, j], (q[i - 1, j - 1] if j else -np.inf)
            q[i, j] = lp[i, j] + max(stay, move)
    d, j = np.zeros(t, np.int64), t - 1
    for i in range(f - 1, -1, -1):
        d[j] += 1
        if i and j and (q[i - 1, j - 1] >= q[i - 1, j] or i == j):
            j -= 1
    return d


def feats(rows, sets, mel):
    m = [mel(torch.from_numpy(sets[r["set"]].wav(r))) for r in rows]
    m = [x[:, : x.shape[1] // 2 * 2] for x in m]
    m = [(x - x.mean(1, keepdim=True)).reshape(80, -1, 2).permute(0, 2, 1).reshape(160, -1) for x in m]
    ml, tl = torch.tensor([x.shape[1] for x in m]), torch.tensor([len(r["tok"]) for r in rows])
    out, tok = torch.zeros(len(m), 160, int(ml.max())), torch.zeros(len(m), int(tl.max()), dtype=torch.long)
    for i, x in enumerate(m):
        out[i, :, : x.shape[1]], tok[i, : tl[i]] = x, torch.tensor(rows[i]["tok"])
    return tok, tl, out, ml


def hiss(data, durs, n=400):
    """Independent check on real speech: is the sound under "s" bright and the sound under vowels not?
    Share of frames with most of their energy above 3 kHz. (Pitch cannot serve: the tracker calls nearly all frames voiced.)"""
    ids = {n: {pico.VOCAB[c] for c in cs} for n, cs in (("s", "s"), ("vowels", "aeiouəɛɔ"), ("m n", "mn"))}
    hit = {n: [] for n in ids}
    rows = [(r, d) for r, d in zip(data.rows, durs) if d]
    for r, d in random.Random(0).sample(rows, min(n, len(rows))):
        x = data.wav(r)[: sum(d) * pico.FRAME].reshape(-1, pico.FRAME)
        e = np.abs(np.fft.rfft(x * np.hanning(pico.FRAME))) ** 2
        bright = e[:, 75:].sum(1) > e[:, 2:75].sum(1)  # 40 Hz per bin
        tok = np.repeat(r["tok"][: len(d)], d)
        for k, want in ids.items():
            hit[k].append(bright[np.isin(tok, list(want))])
    return ", ".join(f"{k} {np.concatenate(h).mean():.3f}" for k, h in hit.items())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("set", type=Path)
    ap.add_argument("replay", type=Path)
    ap.add_argument("--steps", type=int, default=1200)
    ap.add_argument("--batch", type=int, default=24)
    ap.add_argument("--device", default="cpu")
    a = ap.parse_args()
    torch.set_num_threads(4), torch.manual_seed(0)
    rng, dev = random.Random(0), a.device
    sets = [pico.Rows(a.set), pico.Rows(a.replay)]
    for k, s in enumerate(sets):
        for r in s.rows:
            r["set"] = k
            r["fr"] = r["n"] // pico.FRAME
    real = [r for r in sets[0].rows if len(r["tok"]) <= r["fr"]]
    syn = [r for r in sets[1].rows if r["spk"] != HELD_OUT_VOICE]
    test = [r for r in sets[1].rows if r["spk"] == HELD_OUT_VOICE][:100]
    mel, net = pico.Mel(), Aligner().to(dev)
    opt = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 2e-3, a.steps, pct_start=0.1)

    @torch.no_grad()
    def durations(rows):
        net.eval()
        tok, tl, m, ml = feats(rows, sets, mel)
        lp = net(tok.to(dev), tl.to(dev), m.to(dev), ml.to(dev)).log_softmax(-1).cpu().numpy()
        net.train()
        return [best_path(lp[i, : ml[i], : tl[i]] + 0.3 * prior(int(ml[i]), int(tl[i]))) for i in range(len(rows))]

    def report(step, extra=""):
        err = np.concatenate([np.abs(np.cumsum(d)[:-1] - np.cumsum(r["dur"])[:-1])
                              for k in range(0, len(test), 25) for d, r in zip(durations(test[k:k + 25]), test[k:k + 25])])
        print(f"step {step} unseen Pico voice: boundary error mean {err.mean() * 25:.0f} ms, "
              f"within 50 ms {np.mean(err <= 2):.3f}, over 150 ms {np.mean(err > 6):.3f} {extra}", flush=True)

    t0 = time.time()
    for step in range(1, a.steps + 1):
        rows = rng.sample(real, a.batch - 4) + rng.sample(syn, 4)
        tok, tl, m, ml = feats(rows, sets, mel)
        s = net(tok.to(dev), tl.to(dev), m.to(dev), ml.to(dev))
        raw = s.log_softmax(-1)
        ce = torch.stack([F.nll_loss(raw[i, : ml[i]], torch.repeat_interleave(torch.arange(len(r["tok"])), torch.tensor(r["dur"])).to(dev))
                          for i, r in enumerate(rows) if r["set"]]).mean()
        w = max(0.1, 1 - step / (a.steps * 0.5))  # lean on the diagonal early, then let go
        pr = torch.full(s.shape, 0.0)
        for i in range(len(rows)):
            pr[i, : ml[i], : tl[i]] = torch.from_numpy(prior(int(ml[i]), int(tl[i])))
        lp = F.pad((s + w * pr.to(dev)).log_softmax(-1), (1, 0), value=-1.0).log_softmax(-1).transpose(0, 1).cpu()
        tgt = torch.cat([torch.arange(1, int(n) + 1) for n in tl])
        fs = F.ctc_loss(lp, tgt, ml, tl, zero_infinity=True)
        loss = fs + 0.5 * ce
        opt.zero_grad(), loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step(), sched.step()
        if step % 250 == 0 or step == 20:
            report(step, f"| forward-sum {fs.item():.3f} exact {ce.item():.3f} {(time.time() - t0) / step:.2f} s/step")
    torch.save(net.state_dict(), a.set / "aligner.pt")
    order = sorted(range(len(sets[0].rows)), key=lambda i: sets[0].rows[i]["fr"])
    out = [None] * len(order)
    for k in range(0, len(order), 32):
        ids = [i for i in order[k:k + 32] if len(sets[0].rows[i]["tok"]) <= sets[0].rows[i]["fr"]]
        if ids:
            for i, d in zip(ids, durations([sets[0].rows[i] for i in ids])):
                assert d.sum() == sets[0].rows[i]["fr"] and d.min() >= 1
                out[i] = d.tolist()
    (a.set / "dur.jsonl").write_text("".join(json.dumps(x) + "\n" for x in out))
    print("bright frames, real speech:", hiss(sets[0], out), flush=True)
    print("bright frames, Pico exact: ", hiss(sets[1], [r["dur"] for r in sets[1].rows]), flush=True)
    print("COMPLETE", sum(x is not None for x in out), "aligned,", sum(x is None for x in out), "too fast to align", flush=True)


if __name__ == "__main__":
    main()
