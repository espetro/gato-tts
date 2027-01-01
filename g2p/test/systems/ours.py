# /// script
# requires-python = ">=3.12"
# dependencies = []
# ///
"""The packs of this folder through dist/g2p.wasm, in Node."""

if __name__ == "__main__":
    import pathlib, sys
    sys.path[0] = str(pathlib.Path(__file__).parents[1])
    import run
    sys.exit(run.serve())

import functools, os, subprocess

NAME = "ours"
PACKS = {"de-DE": "de", "en-US": "en", "es-ES": "es", "fr-FR": "fr", "it-IT": "it", "ko-KR": "ko", "pt-BR": "pt", "zh-CN": "zh"}
TAGS = tuple(PACKS)
OTHER = str.maketrans({"ʣ": "dz", "ʨ": "tɕ", "ʥ": "dʑ", "ɫ": "l"})  # letters the scorer does not know


@functools.cache
def reader(pack):
    return subprocess.Popen(["uv", "run", "--no-project", "--with", "wasmtime", os.environ["G2P"] + "/test/say.py", pack], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1)


def read_sentence(text, tag):
    p = reader(PACKS[tag])
    p.stdin.write(text.replace("\n", " ") + "\n")
    p.stdin.flush()
    return p.stdout.readline().translate(OTHER).rstrip("\n")
