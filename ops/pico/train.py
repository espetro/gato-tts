#!/usr/bin/env python3
"""Fine-tune Kitten Pico to a new language on real speech.

    python ops/pico/train.py LANG SET REPLAY RUN [--steps 12000]

Each step trains three things at once: the prosody predictor learns durations,
pitch and loudness of whole sentences; the decoder rebuilds a short stretch of
real audio from its phonemes and measured pitch; two discriminators keep the
sound from going dull. Every new speaker gets one learned style vector. A share
of each batch is Pico's own Spanish, so the released voices stay intact and can
pick up the new sounds. Re-running resumes from RUN/last.pt.
"""
import argparse
import json
import os
import random
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
sys.path.insert(0, str(Path(__file__).parent))
import numpy as np  # noqa: E402
import memguard  # noqa: E402
import optim  # noqa: E402
import phonemes  # noqa: E402
import pico  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import torch.nn.functional as F  # noqa: E402
import torchaudio  # noqa: E402
from torch.nn.utils.parametrizations import weight_norm  # noqa: E402

SEG = 64  # decoder stretch, in 25 ms frames; --stretch changes it
VOICED = {pico.VOCAB[c] for c in "aeiouəɛɔɪʊɨyøœɑʏAIOWYmnŋɲlʎrɾjwβðɣ" if c in pico.VOCAB}


class Period(nn.Module):
    def __init__(self, p, c=(16, 64, 128, 256)):
        super().__init__()
        self.p, ch = p, (1, *c)
        self.c = nn.ModuleList(weight_norm(nn.Conv2d(a, b, (5, 1), (1 if i == 4 else 3, 1), (2, 0)))
                               for i, (a, b) in enumerate(zip(ch, c)))
        self.o = weight_norm(nn.Conv2d(c[-1], 1, (3, 1), 1, (1, 0)))

    def forward(self, x):
        x = F.pad(x[:, None], (0, -x.shape[-1] % self.p), "reflect").reshape(len(x), 1, -1, self.p)
        fm = []
        for c in self.c:
            x = F.leaky_relu(c(x), 0.1)
            fm.append(x)
        return self.o(x), fm


class Spectral(nn.Module):
    def __init__(self, n, c=16):
        super().__init__()
        self.n = n
        self.register_buffer("w", torch.hann_window(n), persistent=False)
        self.c = nn.ModuleList(weight_norm(nn.Conv2d(a, c, (5, 5), s, 2)) for a, s in
                               ((1, (2, 1)), (c, (2, 2)), (c, (2, 1)), (c, (2, 2))))
        self.o = weight_norm(nn.Conv2d(c, 1, 3, 1, 1))

    def forward(self, x):
        x = torch.log(torch.stft(x, self.n, self.n // 4, window=self.w, return_complex=True).abs() + 1e-3)[:, None]
        fm = []
        for c in self.c:
            x = F.leaky_relu(c(x), 0.1)
            fm.append(x)
        return self.o(x), fm


class Critics(nn.Module):
    """With `ready`, the period critics start as those of NVIDIA's BigVGAN v2 (MIT), which already
    know what real 24 kHz sound looks like and can judge from the first step."""

    def __init__(self, ready=None):
        super().__init__()
        self.d = nn.ModuleList([Period(p, *([(32, 128, 512, 1024, 1024)] if ready else [])) for p in (2, 3, 5, 7, 11)]
                               + [Spectral(n) for n in (512, 1024, 2048)])
        if ready:
            from safetensors.torch import load_file
            sd = load_file(str(ready))
            for i, d in enumerate(self.d[:5]):
                for k, c in [(f"convs.{j}", c) for j, c in enumerate(d.c)] + [("conv_post", d.o)]:
                    w, q = c.parametrizations.weight, f"discriminators.{i}.{k}."
                    for x, n in ((w.original0, "weight_g"), (w.original1, "weight_v"), (c.bias, "bias")):
                        x.data.copy_(sd.pop(q + n))
            if sd:
                raise SystemExit(f"critic weights left over: {sorted(sd)[:4]}")

    def forward(self, x):
        return [d(x) for d in self.d]


class MelLoss(nn.Module):
    def __init__(self):
        super().__init__()
        self.m = nn.ModuleList(torchaudio.transforms.MelSpectrogram(pico.SR, n, n, n // 4, n_mels=b, power=1)
                               for n, b in ((256, 20), (512, 40), (1024, 80), (2048, 128)))

    def forward(self, a, b):
        return sum((torch.log(m(a) + 1e-4) - torch.log(m(b) + 1e-4)).abs().mean() for m in self.m) / len(self.m)


def trim(r, d, lead=15, trail=17):
    """Cut recorded silence at both ends down to what Pico's own speech has."""
    if d:
        a, b = max(0, d[0] - lead), max(0, d[-1] - trail)
        r["off"], r["f0"] = r["off"] + a * pico.FRAME, r["f0"] + 2 * a
        r["n"], r["nf"] = r["n"] - (a + b) * pico.FRAME, r["nf"] - 2 * (a + b)
        d[0], d[-1] = d[0] - a, d[-1] - b
    return d


def mend(f0, tok, dur):
    """Fill the holes the pitch tracker leaves inside vowels and other voiced sounds. The decoder
    turns every hole into noise, so a voice trained with them stutters."""
    f0, e = f0.copy(), np.cumsum([0] + dur) * 2
    say = np.zeros(len(f0), bool)
    for t, a, b in zip(tok, e, e[1:]):
        if t in VOICED:
            say[a:b] = True
    ok = f0 > 10
    if ok.sum() > 1:
        mid = np.median(f0[ok])
        ok &= (f0 > mid / 1.9) & (f0 < mid * 2.1)  # octave errors
        hole = say & ~ok
        x = np.arange(len(f0))
        f0[hole] = np.exp(np.interp(x[hole], x[ok], np.log(f0[ok])))
    return f0


def load_sets(a):
    real, syn = pico.Rows(a.set), pico.Rows(a.replay)
    for r, line in zip(real.rows, (a.set / "dur.jsonl").open()):
        r["dur"] = trim(r, json.loads(line))
    if a.speakers:
        real.rows = [r for r in real.rows if r["spk"] in a.speakers]
    sets = [real, syn]
    for k, s in enumerate(sets):
        for r in s.rows:
            r["set"] = k
    pick = lambda s, w: [r for r in s.rows if r["split"] == w and r["dur"] and len(r["dur"]) >= 8 and SEG < sum(r["dur"]) <= 400]  # noqa: E731
    return sets, pick(real, "train"), pick(syn, "train"), pick(real, "valid"), pick(syn, "valid")


def collate(rows, sets, mel, loud, rng):
    """Everything on the CPU: the batch, plus one random decoder stretch per row."""
    up = lambda x, m: -(-x // m) * m  # noqa: E731  few distinct sizes: MPS compiles a graph per shape
    b, t, f = len(rows), up(max(len(r["tok"]) for r in rows), 32), up(max(sum(r["dur"]) for r in rows), 64)
    o = {"tok": torch.zeros(b, t, dtype=torch.long), "dur": torch.zeros(b, t, dtype=torch.long),
         "f0": torch.zeros(b, 2 * f), "n": torch.zeros(b, 2 * f), "wav": torch.zeros(b, SEG * pico.FRAME),
         "tl": torch.tensor([len(r["tok"]) for r in rows]), "fl": torch.tensor([sum(r["dur"]) for r in rows])}
    o["say"] = o["tok"].clone().bool()
    at = []
    for i, r in enumerate(rows):
        s, k = sets[r["set"]], sum(r["dur"])
        w, p = torch.from_numpy(s.wav(r)), s.f0(r)
        p = torch.from_numpy(mend(p, r["tok"], r["dur"]) if r["set"] == 0 else p)
        o["tok"][i, : len(r["tok"])], o["dur"][i, : len(r["tok"])] = torch.tensor(r["tok"]), torch.tensor(r["dur"])
        o["say"][i, : len(r["tok"])] = True
        if r["set"] == 0:  # how long a volunteer waits before and after speaking is not worth learning
            o["say"][i, 0] = o["say"][i, len(r["tok"]) - 1] = False
        e = pico.Mel.loudness(mel(w)) * loud["slope"] + loud["offset"]
        o["f0"][i, : min(2 * k, len(p))], o["n"][i, : min(2 * k, len(e))] = p[: 2 * k], e[: 2 * k]
        q = rng.randint(0, k - SEG)
        o["wav"][i] = w[q * pico.FRAME: (q + SEG) * pico.FRAME]
        at.append(q)
    o["at"] = torch.tensor(at)
    return o


class Trainer:
    def __init__(self, a):
        self.a, self.dev = a, a.device
        self.net = pico.load(a.init, lang=a.base, device=self.dev)
        self.start_new_sounds()
        self.sets, self.real, self.syn, self.vreal, self.vsyn = load_sets(a)
        self.loud = json.loads((a.replay / "loudness.json").read_text())
        self.kit = {k: torch.from_numpy(v) for k, v in pico.voices().items()}
        self.spk = sorted({r["spk"] for r in self.sets[0].rows})
        first = {k: torch.from_numpy(v) for k, v in pico.voices(a.base).items()}
        k = list(first)  # Kitten lists two women, then two men
        base = {"f": k[:2], "m": k[2:]}
        init = [torch.stack([first[v].mean(0) for v in base.get(s[-1], k)]).mean(0) for s in self.spk]
        self.style = nn.Parameter(torch.stack(init).to(self.dev))
        self.critics, self.melloss = Critics(a.critics).to(self.dev), MelLoss().to(self.dev)
        bert = [p for n, p in self.net.named_parameters() if n.startswith("bert.")]
        dec = [p for n, p in self.net.named_parameters() if n.startswith("decoder.")]
        rest = [p for n, p in self.net.named_parameters() if not n.startswith(("bert.", "decoder."))]
        self.og = optim.build_adamw([{"params": rest, "lr": a.lr}, {"params": bert, "lr": a.lr / 3},
                                     {"params": dec, "lr": a.lr * a.decoder_lr, "weight_decay": 1e-4 * (a.decoder_lr > 0)},
                                     {"params": [self.style], "lr": a.lr * 5, "weight_decay": 0}], betas=(0.8, 0.99), weight_decay=1e-4)
        self.od = optim.build_adamw(self.critics.parameters(), 1e-4 if a.critics else 2e-4, betas=(0.8, 0.99))
        self.base = [g["lr"] for g in self.og.param_groups]
        self.ema = {k: v.detach().clone() for k, v in self.state().items()}
        self.step = 0
        self.mel = pico.Mel()
        self.checkpoint = memguard.ActivationCheckpoint(self.net.decoder,
                                                        enabled=bool(getattr(a, "checkpoint", False)))
        self.offload = bool(getattr(a, "save_on_cpu", False))

    def start_new_sounds(self):
        with torch.no_grad():
            for emb in (self.net.text_encoder.embedding, self.net.bert.embeddings.word_embeddings):
                for new, old in phonemes.start_from(self.a.lang, self.a.base).items():
                    w = emb.weight
                    w[pico.VOCAB[new]] = w[pico.VOCAB[old]] + 0.1 * w.std() * torch.randn_like(w[0])

    def state(self):
        return {**{f"net.{k}": v for k, v in self.net.state_dict().items()}, "style": self.style.data}

    def styles(self, rows):
        return torch.stack([self.style[self.spk.index(r["spk"])] if r["set"] == 0
                            else self.kit[r["spk"]][min(len(r["tok"]) - 1, 509)].to(self.dev) for r in rows])

    def forward(self, rows, b):
        net, st = self.net, self.styles(rows)
        te, d, soft, bins = pico.encode(net, b["tok"], b["tl"], st)
        al = pico.expand(b["dur"])
        al = F.pad(al, (0, b["f0"].shape[1] // 2 - al.shape[2]))
        fm = ~pico.mask(b["fl"], al.shape[2]).repeat_interleave(2, 1)
        tm = ~pico.mask(b["tl"], b["tok"].shape[1])
        f0, n = net.predictor.F0Ntrain(d.transpose(-1, -2) @ al, st[:, 128:])
        tm = tm & b["say"]
        target = b["dur"].float().clamp(max=50)
        L = {"dur": ((soft - target).abs() * tm).sum() / tm.sum(),
             "bins": (F.binary_cross_entropy_with_logits(bins, (torch.arange(50, device=self.dev) < target[..., None]).float(),
                                                         reduction="none").mean(-1) * tm).sum() / tm.sum(),
             "f0": (F.smooth_l1_loss(f0, b["f0"], reduction="none") * fm).sum() / fm.sum() / 10,
             "loud": ((n - b["n"]).abs() * fm).sum() / fm.sum()}
        i = b["at"][:, None] + torch.arange(SEG, device=self.dev)
        j = 2 * b["at"][:, None] + torch.arange(2 * SEG, device=self.dev)
        asr = (te @ al).gather(2, i[:, None].expand(-1, te.shape[1], -1))
        with memguard.save_on_cpu(self.offload):
            w = self.checkpoint(asr, b["f0"].gather(1, j), b["n"].gather(1, j), st[:, :128]).reshape(len(rows), -1)
        return w, L

    def train_step(self, rows, b):
        lr = min(1, (self.step + 1) / 200) * (1 if self.step < self.a.steps * 0.6 else 0.1 ** ((self.step / self.a.steps - 0.6) / 0.4))
        for g, x in zip(self.og.param_groups, self.base):
            g["lr"] = x * lr
        n, m = len(rows), self.a.piece or len(rows)
        order = [i for k in range(n // m) for i in range(k, n, n // m)]  # every piece gets its share of Spanish
        q = random.Random(self.step).randint(0, SEG // 2) * pico.FRAME
        # The critics see every other row, but a piece of one row must still
        # leave them something to judge, or the step's critic pass is empty.
        heard = (slice(0, None, 2) if m == 1 else slice(self.step % 2, None, 2),
                 slice(q, q + SEG // 2 * pico.FRAME))
        self.og.zero_grad(), self.od.zero_grad()
        out = {}
        for k in range(0, n, m):
            i = order[k:k + m]
            part = b if m == n else {x: y[torch.tensor(i, device=y.device)] for x, y in b.items()}
            L = self.piece_step([rows[j] for j in i], part, heard, m / n, last=k + m >= n)
            for x, y in L.items():
                out[x] = out.get(x, 0) + y.detach() * m / n
        gn = torch.nn.utils.clip_grad_norm_([p for q in self.og.param_groups for p in q["params"]], 5.0)
        if not torch.isfinite(gn):
            self.bad = getattr(self, "bad", 0) + 1
            if self.bad > 20:
                raise SystemExit("more than 20 non-finite steps, stopping")
        else:
            self.og.step()
        self.step += 1
        k = min(0.999, self.step / (self.step + 50))
        with torch.no_grad():
            for n, v in self.state().items():
                self.ema[n].lerp_(v, 1 - k) if v.is_floating_point() else self.ema[n].copy_(v)
        return {**out, "grad": gn}

    def piece_step(self, rows, b, heard, share, last):
        """Add the gradients of one piece of the batch. The critics learn from all pieces and
        update before the last one is judged, so a batch in one piece is judged by updated critics."""
        w, L = self.forward(rows, b)
        L["mel"] = self.melloss(w, b["wav"])
        ld, g = torch.zeros(()), 0.0
        if self.step >= self.a.critic_warmup - 500:
            dr, df = self.critics(b["wav"][heard]), self.critics(w[heard].detach())
            ld = sum(((r - 1) ** 2).mean() + (f ** 2).mean() for (r, _), (f, _) in zip(dr, df)) / len(dr)
            (ld * share).backward()
            if last:
                torch.nn.utils.clip_grad_norm_(self.critics.parameters(), 5.0)
                self.od.step()
        if self.step >= self.a.critic_warmup:
            self.critics.requires_grad_(False)  # they only judge here
            dr, dg = self.critics(b["wav"][heard]), self.critics(w[heard])
            L["adv"] = sum(((f - 1) ** 2).mean() for f, _ in dg) / len(dg)
            L["match"] = sum((x - y).abs().mean() for (_, p), (_, q) in zip(dr, dg) for x, y in zip(p, q)) / len(dg)
            g = L["adv"] + 2 * L["match"]
        loss = 5 * L["mel"] + g + 0.5 * L["dur"] + 5 * L["bins"] + L["f0"] + 0.5 * L["loud"]
        try:
            (loss * share).backward()
        finally:
            self.critics.requires_grad_(True)  # also after a failed step, so a retry can train them
        return {**L, "critic": ld}

    def batch(self, rows, seed):
        return rows, collate(rows, self.sets, self.mel, self.loud, random.Random(seed))

    def sample(self, seed):
        """Clips of similar length: less padding, which the model's norms would average over."""
        r, a = random.Random(seed), self.a
        size = lambda x: sum(x["dur"])  # noqa: E731
        pool = sorted(r.sample(self.real, min(len(self.real), 8 * a.batch)), key=size)
        n = a.batch - a.rehearse
        q = r.randint(0, len(pool) - n)
        rows = pool[q:q + n]
        mid = size(rows[n // 2])
        syn = sorted(r.sample(self.syn, min(len(self.syn), 8 * a.rehearse)), key=lambda x: abs(size(x) - mid))
        return self.batch(rows + syn[:a.rehearse], seed)

    def to(self, b):
        return {k: v.to(self.dev) for k, v in b.items()}

    @torch.no_grad()
    def validate(self):
        live = {k: v.clone() for k, v in self.state().items()}
        self.put(self.ema)
        self.net.eval()
        out = {}
        for name, rows in (("new", self.vreal[:96]), ("spanish", self.vsyn[:48])):
            acc = []
            m = self.a.piece or 16
            for k in range(0, len(rows), m):
                r, b = self.batch(rows[k:k + m], k)
                w, L = self.forward(r, self.to(b))
                L["mel"] = self.melloss(w, b["wav"].to(self.dev))
                acc.append({x: float(y) for x, y in L.items()})
            out[name] = {x: round(float(np.mean([q[x] for q in acc])), 4) for x in acc[0]}
        self.net.train()
        self.put(live)
        return out

    def put(self, sd):
        self.net.load_state_dict({k[4:]: v for k, v in sd.items() if k.startswith("net.")})
        self.style.data.copy_(sd["style"])

    def save(self, run, keep=False):
        from safetensors.torch import save_file
        cpu = {k[4:]: v.detach().cpu().contiguous() for k, v in self.ema.items() if k.startswith("net.")}
        out = [run / "ema"] + ([run / f"step{self.step:06d}"] if keep else [])
        for p in out:
            save_file(cpu, str(p) + ".safetensors")
            np.savez(str(p) + ".voices.npz", **{s: self.ema["style"][i].cpu().numpy() for i, s in enumerate(self.spk)})
        tmp = run / "last.tmp"
        torch.save({"step": self.step, "live": self.state(), "ema": self.ema, "critics": self.critics.state_dict(),
                    "og": self.og.state_dict(), "od": self.od.state_dict()}, tmp)
        tmp.rename(run / "last.pt")

    def resume(self, run):
        s = torch.load(run / "last.pt", map_location=self.dev, weights_only=True)
        self.put(s["live"])
        self.ema, self.step = s["ema"], s["step"]
        self.critics.load_state_dict(s["critics"]), self.og.load_state_dict(s["og"]), self.od.load_state_dict(s["od"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("lang")
    ap.add_argument("set", type=Path)
    ap.add_argument("replay", type=Path)
    ap.add_argument("run", type=Path)
    ap.add_argument("--init", type=Path, default=None, help="start weights, default the released Pico of --base")
    ap.add_argument("--base", choices=("es", "ru", "de"), default=None,
                    help="released language to start from; default is what RUN/base says, else es. Rehearsal stays Spanish")
    ap.add_argument("--steps", type=int, default=12000)
    ap.add_argument("--stop-step", type=int, default=None)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--rehearse", type=int, default=4, help="Spanish rows per batch")
    ap.add_argument("--piece", type=int, default=0,
                    help="split each batch into pieces of this many rows to save memory; 4 fits in 3 GB of GPU memory, 0 = whole batch")
    ap.add_argument("--max-gb", type=float, default=0, help="stop with an error rather than use more GPU memory than this")
    ap.add_argument("--checkpoint", action="store_true",
                    help="recompute each generator submodule in the backward pass instead of "
                         "saving its activations: bit-identical gradients, 66% less peak memory "
                         "at batch 16 and stretch 64, for about 1.3x compute")
    ap.add_argument("--save-on-cpu", action="store_true",
                    help="move saved activations to CPU memory: 20x less live memory at 9.7x "
                         "wall-clock, a safety net rather than an optimization")
    ap.add_argument("--memory-ladder", action="store_true",
                    help="on an out-of-memory error, step down through checkpointing, piece, "
                         "stretch, micro-batch and CPU offload instead of dying")
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--critic-warmup", type=int, default=4000,
                    help="step at which the critics start to steer the sound; they train alone for 500 steps before")
    ap.add_argument("--critics", type=Path, default=None,
                    help="period critics to start from (critics/mpd24k.safetensors); use with --critic-warmup 0")
    ap.add_argument("--decoder-lr", type=float, default=1.0, help="decoder learning rate as a share of --lr; 0 keeps Kitten's sound")
    ap.add_argument("--stretch", type=int, default=64, help="length the decoder is trained on, in 25 ms frames")
    ap.add_argument("--speakers", nargs="+", default=None, help="use only these speakers")
    ap.add_argument("--valid-every", type=int, default=500)
    ap.add_argument("--keep-every", type=int, default=5000)
    ap.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    if (a.run / "args").exists():  # a run may carry its own options; they win over the command line
        a = ap.parse_args(sys.argv[1:] + (a.run / "args").read_text().split())
    global SEG
    SEG = a.stretch
    if a.piece and (a.piece < 2 or a.batch % a.piece):
        ap.error("--piece must be at least 2 and divide --batch")
    if a.max_gb and a.device == "mps":
        torch.mps.set_per_process_memory_fraction(a.max_gb * 1e9 / torch.mps.recommended_max_memory())
    a.run.mkdir(parents=True, exist_ok=True)
    said = a.run / "base"
    if a.base is None:
        a.base = said.read_text().strip() if said.exists() else "es"
    if a.base != "es" and (a.lang, a.base) not in phonemes.START_FROM_BASE:
        ap.error(f"no sound mapping for {a.lang} from {a.base}")
    said.write_text(a.base + "\n")
    torch.manual_seed(0)
    t = Trainer(a)
    if (a.run / "last.pt").exists():
        t.resume(a.run)
    log = (a.run / "log.jsonl").open("a")

    def say(**k):
        log.write(json.dumps(k) + "\n"), log.flush()
        print(json.dumps(k), flush=True)

    say(event="start", step=t.step, real=len(t.real), rehearse=len(t.syn), device=str(a.device),
        optimizer=optim.optimizer_backend(), checkpoint=bool(a.checkpoint),
        save_on_cpu=bool(a.save_on_cpu), memory_ladder=bool(a.memory_ladder),
        args={k: str(v) for k, v in vars(a).items()})
    say(event="valid", step=t.step, **t.validate())
    t.net.train()
    stop = min(a.steps, a.stop_step or a.steps)
    ladder = memguard.DegradationLadder(
        state=memguard.LadderState(piece=a.piece, stretch=a.stretch, micro_batch=a.batch),
        min_stretch=16, min_micro_batch=1,
    )
    with ThreadPoolExecutor(3) as ex:
        def make(s):
            return ex.submit(t.sample, s)
        q = [make(t.step + i) for i in range(4)]
        t0, s0 = time.time(), t.step
        while t.step < stop:
            rows, b = q.pop(0).result()
            q.append(make(t.step + 4))
            while True:
                try:
                    L = t.train_step(rows, t.to(b))
                    break
                except (RuntimeError, torch.OutOfMemoryError) as e:
                    if not (a.memory_ladder and memguard.is_out_of_memory(e)):
                        raise
                    say(event="memory_oom", step=t.step, error=str(e)[:200], **ladder.state.as_dict())
                    t.og.zero_grad(set_to_none=True), t.od.zero_grad(set_to_none=True)
                    t.critics.requires_grad_(True)
                    try:
                        ladder.step_down()
                    except RuntimeError as exhausted:
                        say(event="memory_ladder_exhausted", step=t.step, error=str(exhausted)[:200])
                        raise
                    st = ladder.state
                    # Re-shape the batch to the new micro-batch, keeping the
                    # effective batch invariant: the accumulation count
                    # compensates for the smaller chunk. `stretch` is assigned
                    # through the module-level SEG, which main() already
                    # declares global at its top.
                    a.piece = memguard.clamp_piece(st.piece or st.micro_batch, st.micro_batch)
                    a.stretch = st.stretch
                    SEG = a.stretch
                    t.checkpoint.set_enabled(st.checkpoint)
                    t.offload = st.offload
                    say(event="memory_ladder", step=t.step, **st.as_dict())
                    if a.device == "mps":
                        torch.mps.empty_cache()
            if t.step % 50 == 0 or t.step in (1, 10):
                mem = torch.mps.driver_allocated_memory() / 1e9 if a.device == "mps" else 0
                say(event="step", step=t.step, s_per_step=round((time.time() - t0) / (t.step - s0), 3), gb=round(mem, 1),
                    **{k: round(float(v.detach()), 4) for k, v in L.items()})
                if mem > 9:
                    torch.mps.empty_cache()
            if t.step % a.valid_every == 0 or t.step == stop:
                say(event="valid", step=t.step, **t.validate())
                t.save(a.run, keep=t.step % a.keep_every == 0)
    say(event="done", step=t.step)


if __name__ == "__main__":
    main()
