"""Pack one voice of a kitten voices_*.npz into TVP1 (fp16, little endian).

usage: pack_voice.py voices_en.npz <voice-key> out.tvp [fp16|fp32]
"""
import struct
import sys

import numpy as np


def pack(npz_path: str, key: str, out: str, fmt: str = "fp16") -> int:
    with np.load(npz_path) as z:
        arr = z[key].astype(np.float32)
    rows, dim = arr.shape
    magic, dt = (b"TVP1", "<f2") if fmt == "fp16" else (b"TVP2", "<f4")
    blob = magic + struct.pack("<HH", rows, dim) + arr.astype(dt).tobytes()
    with open(out, "wb") as f:
        f.write(blob)
    return len(blob)


if __name__ == "__main__":
    print(pack(*sys.argv[1:5]))
