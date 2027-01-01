"""Scores packs on the sealed benchmarks of tinyg2p (benchmark/ in its repository): uv run --with wasmtime test/score.py <benchmark dir> [tag ...]

Prints totals only. Nobody who writes rules reads the reference readings, so do not print them here."""

import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
TAGS = {"de-DE": "de", "en-US": "en", "es-ES": "es", "fr-FR": "fr", "it-IT": "it", "ko-KR": "ko", "pt-BR": "pt", "zh-CN": "zh"}
# Letters of ours that the scorer does not know.
OTHER = str.maketrans({"ʣ": "dz", "ʨ": "tɕ", "ʥ": "dʑ", "ɫ": "l"})


def read(language: str, lines: list[str]) -> list[str]:
    out = subprocess.run([sys.executable, HERE / "say.py", language], input="\n".join(lines), capture_output=True, text=True, check=True)
    return out.stdout.translate(OTHER).split("\n")[: len(lines)]


def main() -> None:
    sys.path.insert(0, sys.argv[1])
    import score

    for tag in sys.argv[2:] or [t for t, p in TAGS.items() if (HERE.parent / "packs" / p / "pack.toml").exists()]:
        groups = score.bench(tag)
        words = [r[2] for _, rows in groups for r in rows]
        n, both, phones = score.score(tag, read(TAGS[tag], [s.replace("\n", " ") for s, _ in groups]), read(TAGS[tag], words))
        print(f"{tag}: {n} words, {both:.2f}% wrong, {phones:.2f}% without counting stress")


main()
