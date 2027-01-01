"""The tests run the shipped artifact, dist/g2p.wasm (engine/build.sh), with packs built from the sources."""

import sys
from functools import cache
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "py"))

from gato_build import build  # noqa: E402
from gato_g2p import G2P  # noqa: E402

WASM = ROOT / "dist" / "g2p.wasm"


@cache
def engine(language: str) -> G2P:
    return G2P(WASM, build(language))


def load(data: bytes) -> G2P:
    return G2P(WASM, data)
