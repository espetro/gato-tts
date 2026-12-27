"""The training step of tag.py in MLX, for Macs: the same net, loss and optimizer, on the GPU.

The weights and the optimizer stay fp32 and the products are done in `format`. tag.py picks this with --runtime mlx.
"""
import mlx.core as mx
import numpy as np
import torch

SCALE = 1024  # the loss is multiplied by this and the gradients divided: small ones would be 0 in fp16


def dropped(x, rate, key):
    return x if not rate else x * mx.random.bernoulli(1 - rate, x.shape, key=key).astype(x.dtype) / (1 - rate)


def forward(p, x, layers, rate, key):
    """Logits of every letter, one position after the other: (letters * rows, labels)."""
    keys = mx.random.split(key, layers + 2)
    rows, n = x.shape
    x = dropped(p["embed.weight"][x.T], rate, keys[0])  # (letters, rows, embed)
    for layer in range(layers):
        if layer:
            x = dropped(x, rate, keys[layer])
        sides = []
        for side in ("", "_reverse"):
            w = {k: p[f"gru.{k}_l{layer}{side}"] for k in ("weight_ih", "weight_hh", "bias_ih", "bias_hh")}
            size = w["weight_hh"].shape[1]
            seen = mx.split(x @ w["weight_ih"].T + w["bias_ih"], n)  # one split: a slice for each letter makes the gradient quadratic
            h, out = mx.zeros((rows, size), x.dtype), [None] * n
            for t in reversed(range(n)) if side else range(n):
                ar, az, an = mx.split(seen[t][0], 3, axis=1)
                br, bz, bn = mx.split(h @ w["weight_hh"].T + w["bias_hh"], 3, axis=1)
                new = mx.tanh(an + mx.sigmoid(ar + br) * bn)
                h = out[t] = new + mx.sigmoid(az + bz) * (h - new)
            sides.append(mx.stack(out))
        x = mx.concatenate(sides, axis=2)
    x = dropped(x, rate, keys[-1])
    return (x @ p["out.weight"].T + p["out.bias"]).reshape(n * rows, -1)


def loss_of(p, x, y, layers, rate, key, dtype, smooth):
    z = forward({k: a.astype(dtype) for k, a in p.items()}, x, layers, rate, key).astype(mx.float32)
    y = y.T.reshape(-1)
    seen, z = y >= 0, z - mx.logsumexp(z, axis=1, keepdims=True)
    right = mx.take_along_axis(z, mx.maximum(y, 0)[:, None], axis=1)[:, 0]
    return -(((1 - smooth) * right + smooth * z.mean(1)) * seen).sum() / seen.sum()


class Trainer:
    def __init__(self, net, layers, dropout, format="fp16", decay=0.01, smooth=0.05, clip=1.0):
        dtype = {"fp32": mx.float32, "fp16": mx.float16, "bf16": mx.bfloat16}[format]
        self.p = {k: mx.array(v.detach().cpu().numpy()) for k, v in net.state_dict().items()}
        self.m, self.v = ({k: mx.zeros_like(a) for k, a in self.p.items()} for _ in range(2))
        self.n, self.skipped = 0, 0

        def step(p, m, v, x, y, key, rate, b1, n):
            loss, g = mx.value_and_grad(lambda p: loss_of(p, x, y, layers, dropout, key, dtype, smooth) * SCALE)(p)
            g = {k: a.astype(mx.float32) / SCALE for k, a in g.items()}
            size = mx.sqrt(sum((a * a).sum() for a in g.values()))
            fine, cut = mx.isfinite(size), mx.minimum(1.0, clip / (size + 1e-6))
            to = lambda new, old: {k: mx.where(fine, new[k], old[k]) for k in old}
            m2 = {k: b1 * m[k] + (1 - b1) * cut * g[k] for k in p}
            v2 = {k: 0.999 * v[k] + 0.001 * mx.square(cut * g[k]) for k in p}
            p2 = {k: p[k] * (1 - rate * decay) - rate * m2[k] / (1 - b1**n) / (mx.sqrt(v2[k] / (1 - 0.999**n)) + 1e-8) for k in p}
            return to(p2, p), to(m2, m), to(v2, v), loss / SCALE, fine

        self.one = mx.compile(step)

    def step(self, x, y, rate, b1):
        """One step on a batch of tag.py. Returns the loss, or None when the gradients were too large for the format."""
        x, y = x.numpy().astype(np.int32), y.numpy().astype(np.int32)
        full = 1 << (len(x) - 1).bit_length()  # few batch sizes, as each one is compiled; empty rows do not count in the loss
        x, y = np.pad(x, ((0, full - len(x)), (0, 0))), np.pad(y, ((0, full - len(y)), (0, 0)), constant_values=-100)
        self.n += 1
        self.p, self.m, self.v, loss, fine = self.one(self.p, self.m, self.v, mx.array(x), mx.array(y), mx.random.key(self.n),
                                                      mx.array(rate, mx.float32), mx.array(b1, mx.float32), mx.array(self.n, mx.float32))
        mx.eval(self.p, self.m, self.v, loss, fine)
        if not fine.item():
            self.skipped += 1
            return None
        return loss.item()

    def give(self, net):
        """Puts the weights into the PyTorch net, which does the scoring and writes the files."""
        net.load_state_dict({k: torch.from_numpy(np.array(a)) for k, a in self.p.items()})

    def state(self):
        return dict(n=self.n, **{part: {k: torch.from_numpy(np.array(a)) for k, a in getattr(self, part).items()} for part in "mv"})

    def restore(self, net, state):
        self.p = {k: mx.array(v.cpu().numpy()) for k, v in net.state_dict().items()}
        self.n = state["n"]
        for part in "mv":
            setattr(self, part, {k: mx.array(v.cpu().numpy()) for k, v in state[part].items()})
