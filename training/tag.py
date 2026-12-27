"""Trains the small net of a g2p pack: a label for every letter. Writes the net.json and net.bin that g2p/engine reads.

python tag.py <rows.tsv> <out dir> [--sentences] [--keep] [--marks ...] [--hidden 128] [--epochs 20] ...

A row is the letters, a tab, and one label per letter with spaces between ("-" is no label). It saves its state after
every epoch and goes on from there when started again. A fixed part of the rows is held out and only used for the score.
"""
import argparse, json, random, struct, time, zlib
from array import array
from collections import Counter, defaultdict
from pathlib import Path

import torch
from torch import nn


class Tagger(nn.Module):
    def __init__(self, letters, labels, embed, hidden, layers, dropout):
        super().__init__()
        self.embed = nn.Embedding(letters + 1, embed)
        self.gru = nn.GRU(embed, hidden, layers, batch_first=True, bidirectional=True, dropout=dropout if layers > 1 else 0)
        self.drop = nn.Dropout(dropout)
        self.out = nn.Linear(2 * hidden, labels)

    def forward(self, x):
        return self.out(self.drop(self.gru(self.drop(self.embed(x)))[0]))


def int8(m):
    """Rows of int8, each with the scale that its largest value needs."""
    scale = m.abs().amax(1, keepdim=True).clamp(min=1e-8) / 127
    return scale, (m / scale).round().clamp(-127, 127)


def matrices(net):
    """The weights in the order of engine/src/net.rs, with whether they are stored in 8 bits."""
    yield net.embed.weight, True
    for layer in range(net.gru.num_layers):
        for side in ("", "_reverse"):
            for name in ("weight_ih", "weight_hh", "bias_ih", "bias_hh"):
                yield getattr(net.gru, f"{name}_l{layer}{side}"), name.startswith("weight")
    yield net.out.weight, True
    yield net.out.bias, False


def export(net, shape, out):
    data = b""
    with torch.no_grad():
        for m, small in matrices(net):
            if not small:
                data += struct.pack(f"<{m.numel()}f", *m.tolist())
                continue
            scale, values = int8(m)
            for s, row in zip(scale[:, 0].tolist(), values.to(torch.int8)):
                data += struct.pack("<f", s) + bytes(x & 255 for x in row.tolist())
            m.copy_(values * scale)  # scores after this are those of the stored net
    (out / "net.bin").write_bytes(data)
    (out / "net.json").write_text(json.dumps(shape, ensure_ascii=False) + "\n", encoding="utf8")


def batches(rows, size, shuffle):
    """Words of one length go together. Sentences are filled up with spaces, which the net also meets in real text."""
    groups = defaultdict(list)
    for r in rows:
        groups[len(r[0]) if len(r[0]) <= 24 else 24 + -(-(len(r[0]) - 24) // 16) * 16].append(r)
    out = [(n, g[i:i + size]) for n, g in groups.items() for g in [random.sample(g, len(g)) if shuffle else g] for i in range(0, len(g), size)]
    if shuffle:
        random.shuffle(out)
    for n, g in out:
        x = torch.zeros(len(g), n, dtype=torch.long)
        y = torch.full((len(g), n), -100)
        for i, (a, b) in enumerate(g):
            x[i, :len(a)] = torch.tensor(a.tolist())
            y[i, :len(b)] = torch.tensor(b.tolist())
            if len(a) < n:
                x[i, len(a):] = space
        yield x, y


def score(net, rows, device, size):
    net.eval()
    right = letters = whole = 0
    with torch.no_grad():
        for x, y in batches(rows, size, False):
            good = (net(x.to(device)).argmax(-1).cpu() == y) | (y == -100)
            seen = y != -100
            right += (good & seen).sum().item()
            letters += seen.sum().item()
            whole += good.all(1).sum().item()
    net.train()
    return right / letters, whole / len(rows)


def begin(net, start, letters, labels):
    """The weights of the net in `start`. The rows of a letter or label move to its number here, and a new one keeps its own."""
    old = torch.load(start / "state.pt", map_location="cpu", weights_only=True)["net"]
    shape = json.loads((start / "net.json").read_text(encoding="utf8"))
    here = net.state_dict()
    for name, value in here.items():
        if old[name].shape[1:] != value.shape[1:]:
            raise SystemExit(f"{name}: {tuple(old[name].shape)} in {start}, {tuple(value.shape)} here")
        now = [None, *letters] if value.shape[0] == len(letters) + 1 and value.dim() == 2 and name.startswith("embed") else labels if name.startswith("out") else None
        if now is None:
            here[name] = old[name]
            continue
        before = {x: i for i, x in enumerate([None, *shape["letters"]] if name.startswith("embed") else [l or "-" for l in shape["labels"]])}
        for i, x in enumerate(now):
            if x in before:
                value[i] = old[name][before[x]]
    net.load_state_dict(here)


def main():
    global space
    p = argparse.ArgumentParser()
    p.add_argument("rows")
    p.add_argument("out", type=Path)
    p.add_argument("--sentences", action="store_true")
    p.add_argument("--keep", action="store_true")
    p.add_argument("--marks", default="")
    p.add_argument("--start", type=Path, help="the out dir of a net trained before: go on from its weights, for a corrected or larger table")
    p.add_argument("--embed", type=int, default=32)
    p.add_argument("--hidden", type=int, default=128)
    p.add_argument("--layers", type=int, default=2)
    p.add_argument("--dropout", type=float, default=0.2)
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--batch", type=int, default=256)
    p.add_argument("--rate", type=float, default=3e-3)
    p.add_argument("--held", type=float, default=0.02)
    p.add_argument("--device", default="cpu")
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--runtime", choices=["torch", "mlx"], default="torch", help="mlx trains on the GPU of a Mac and is several times faster for words")
    p.add_argument("--format", choices=["fp32", "fp16", "bf16"], default="fp16", help="of the products with --runtime mlx")
    a = p.parse_args()
    torch.set_num_threads(a.threads)
    a.out.mkdir(parents=True, exist_ok=True)

    known = {}  # one string per label, however many rows there are
    text = [l.rstrip("\n").split("\t") for l in open(a.rows, encoding="utf8")]
    text = [(w, [known.setdefault(x, x) for x in l.split(" ")]) for w, l in text]
    letters = [c for c, n in Counter(c for w, _ in text for c in w).most_common() if n >= 10]
    labels = [l for l, _ in Counter(l for _, ls in text for l in ls).most_common()]
    letter, label = {c: i + 1 for i, c in enumerate(letters)}, {l: i for i, l in enumerate(labels)}
    space = letter.get(" ", 0)
    rows = [(array("H", [letter.get(c, 0) for c in w]), array("H", [label[l] for l in ls])) for w, ls in text]
    # The rows held out depend on their letters alone, so that they stay the same when the table grows.
    held = [zlib.crc32(w.encode()) % 10000 < a.held * 10000 for w, _ in text]
    train = [r for r, h in zip(rows, held) if not h]
    test = [r for r, h in zip(rows, held) if h]
    shape = dict(letters=letters, embed=a.embed, hidden=a.hidden, layers=a.layers, labels=["" if l == "-" else l for l in labels],
                 keep=a.keep, sentences=a.sentences, marks=list(a.marks))

    torch.manual_seed(0)
    net = Tagger(len(letters), len(labels), a.embed, a.hidden, a.layers, a.dropout).to(a.device)
    if a.start:
        begin(net, a.start, letters, labels)
    steps = sum(1 for _ in batches(train, a.batch, False)) * a.epochs
    optimizer = torch.optim.AdamW(net.parameters(), lr=a.rate, weight_decay=0.01)
    plan = torch.optim.lr_scheduler.OneCycleLR(optimizer, a.rate, total_steps=steps + 1, pct_start=0.1)
    loss_of = nn.CrossEntropyLoss(ignore_index=-100, label_smoothing=0.05)
    print(f"{len(train)} rows, {len(test)} held out, {len(labels)} labels, {sum(x.numel() for x in net.parameters())} weights, {steps} steps", flush=True)

    mlx = None
    if a.runtime == "mlx":
        from tag_mlx import Trainer
        mlx = Trainer(net, a.layers, a.dropout, a.format)

    first, saved = 0, a.out / "state.pt"
    if saved.exists():
        state = torch.load(saved, map_location=a.device, weights_only=True)
        net.load_state_dict(state["net"])
        if (mlx is None) != ("mlx" not in state):
            raise SystemExit(f"{saved} is from the other runtime")
        if mlx:
            mlx.restore(net, state["mlx"])
        optimizer.load_state_dict(state["optimizer"])
        plan.load_state_dict(state["plan"])
        first = state["epoch"]
    for epoch in range(first, a.epochs):
        random.seed(epoch)
        began, total, n = time.time(), 0.0, 0
        for x, y in batches(train, a.batch, True):
            if mlx:
                loss = mlx.step(x, y, plan.get_last_lr()[0], optimizer.param_groups[0]["betas"][0])
                optimizer.step()  # has no gradients and does nothing; the plan wants it
                plan.step()
                if loss is not None:
                    total, n = total + loss, n + 1
                continue
            loss = loss_of(net(x.to(a.device)).flatten(0, 1), y.to(a.device).flatten())
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            optimizer.step()
            plan.step()
            total, n = total + loss.item(), n + 1
        if mlx:
            mlx.give(net)
        tmp = a.out / "state.tmp"
        torch.save(dict(**(dict(mlx=mlx.state()) if mlx else {}), net=net.state_dict(), optimizer=optimizer.state_dict(), plan=plan.state_dict(), epoch=epoch + 1), tmp)
        tmp.replace(saved)
        r, w = score(net, test, a.device, a.batch)
        print(f"epoch {epoch + 1} loss {total / n:.3f} held out: {100 * r:.2f}% of letters, {100 * w:.2f}% of rows; {time.time() - began:.0f} s", flush=True)

    net = net.cpu()
    export(net, shape, a.out)
    r, w = score(net, test, "cpu", a.batch)
    print(f"stored in 8 bits: {100 * r:.2f}% of letters, {100 * w:.2f}% of rows", flush=True)
    # What the stored net says for rows it has not seen. The engine has to say the same.
    net.eval()
    n = 0
    with torch.no_grad(), open(a.out / "sample.tsv", "w", encoding="utf8") as f:
        for w, h in zip((w for w, _ in text), held):
            if not h or (n := n + 1) > 500:
                continue
            if a.sentences:
                w = f" {w.strip()} "  # so does the engine
            said = [labels[i] for i in net(torch.tensor([[letter.get(c, 0) for c in w]]))[0].argmax(-1).tolist()]
            f.write((w[1:-1] + "\t" + " ".join(said[1:-1]) if a.sentences else w + "\t" + " ".join(said)) + "\n")
    (a.out / "done").write_text("")


if __name__ == "__main__":
    main()
