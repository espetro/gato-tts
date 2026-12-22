"""Tokenizer fertility probe (docs/research/2026-12-22-width-reduction-tokenizer-design.md).

Measures how many tokenizer pieces a text needs per word and per character,
and how often it falls back to byte pieces. This is the viability number for
a unified multilingual tokenizer: byte_fallback guarantees coverage, so the
risk that decides go/no-go is fertility (pieces per word grows -> longer
token sequences -> more conditioning compute and a harder training problem).

Corpus sources are local only (shard manifests and hardtext suites); nothing
is downloaded and nothing writes to eval/.

Usage:
    .venv/bin/python -m training.fertility \
        --tokenizer training/assets/ko/ko_tokenizer.json \
        --tokenizer-name ko \
        --texts ops/kaggle/shard_kernel/out-ko/shard/shard_manifest.jsonl \
        --hardtext eval/ttseval/suites/hardtext-ko.jsonl
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass, field
from pathlib import Path

BYTE_PIECE_PREFIX = "<0x"


@dataclass
class FertilityReport:
    tokenizer: str
    sources: list = field(default_factory=list)
    pieces_total: int = 0
    words_total: int = 0
    chars_total: int = 0
    byte_fallback_pieces: int = 0

    @property
    def pieces_per_word(self) -> float:
        return self.pieces_total / max(1, self.words_total)

    @property
    def pieces_per_char(self) -> float:
        return self.pieces_total / max(1, self.chars_total)

    @property
    def byte_fallback_rate(self) -> float:
        return self.byte_fallback_pieces / max(1, self.pieces_total)

    def to_dict(self) -> dict:
        return {
            "tokenizer": self.tokenizer,
            "sources": self.sources,
            "pieces_total": self.pieces_total,
            "words_total": self.words_total,
            "chars_total": self.chars_total,
            "pieces_per_word": round(self.pieces_per_word, 4),
            "pieces_per_char": round(self.pieces_per_char, 4),
            "byte_fallback_rate": round(self.byte_fallback_rate, 6),
        }


def _load_tokenizer(path: str | Path):
    from tokenizers import Tokenizer

    return Tokenizer.from_file(str(path))


def _texts_from_shard_manifest(path: Path) -> list[str]:
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    return [r["transcript"] for r in rows if r.get("transcript")]


def _texts_from_hardtext(path: Path) -> list[str]:
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    out = []
    for row in rows:
        text = row.get("text") or row.get("reference") or ""
        if text:
            out.append(text)
    return out


def measure(tokenizer_path: str | Path, tokenizer_name: str,
            texts: list[str], source_label: str) -> FertilityReport:
    tok = _load_tokenizer(tokenizer_path)
    report = FertilityReport(tokenizer=tokenizer_name)
    report.sources.append(source_label)
    for text in texts:
        encoding = tok.encode(text)
        report.pieces_total += len(encoding.ids)
        report.words_total += max(1, len(text.split()))
        report.chars_total += len(text)
        report.byte_fallback_pieces += sum(
            1 for piece in encoding.tokens if piece.startswith(BYTE_PIECE_PREFIX)
        )
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--tokenizer", required=True)
    parser.add_argument("--tokenizer-name", default=None)
    parser.add_argument("--texts", action="append", default=[],
                        help="shard manifest jsonl (transcript column)")
    parser.add_argument("--hardtext", action="append", default=[],
                        help="hardtext suite jsonl")
    args = parser.parse_args(argv)

    name = args.tokenizer_name or Path(args.tokenizer).stem
    merged = FertilityReport(tokenizer=name)
    for path_str in list(args.texts) + list(args.hardtext):
        path = Path(path_str)
        if not path.exists():
            print(f"missing source, skipped: {path}")
            continue
        kind = "shard" if path.name == "shard_manifest.jsonl" else "hardtext"
        texts = (_texts_from_shard_manifest(path) if kind == "shard"
                 else _texts_from_hardtext(path))
        part = measure(args.tokenizer, name, texts, f"{kind}:{path}")
        merged.pieces_total += part.pieces_total
        merged.words_total += part.words_total
        merged.chars_total += part.chars_total
        merged.byte_fallback_pieces += part.byte_fallback_pieces
        merged.sources.append(part.sources[0])
        print(json.dumps({**part.to_dict(), "source": part.sources[0]}, indent=2))
    print(json.dumps(merged.to_dict(), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
