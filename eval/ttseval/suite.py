"""Hard-text evaluation suites.

Suites are versioned JSONL files, one utterance per line:
{"id": "en-numbers-001", "lang": "en", "category": "numbers", "text": "..."}

Categories are deliberate adversarial classes: numbers, dates, currency,
ordinals, urls, emails, phones, abbreviations, homographs, names, longform,
punctuation, codemix. A regression in any single category blocks shipping,
whatever the average says.

The hard-text suite is the default and the only one the shipping gate reads.
Other suites live beside it as <suite>-<lang>.jsonl; `plain` is ordinary prose
without digits or symbols, to tell whether a model speaks intelligibly at all
before text normalization enters the picture.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

SUITES_DIR = Path(__file__).parent / "suites"

CATEGORIES = (
    "numbers",
    "dates",
    "currency",
    "ordinals",
    "urls",
    "emails",
    "phones",
    "abbreviations",
    "homographs",
    "names",
    "longform",
    "punctuation",
    "codemix",
    "prose",
)


@dataclass(frozen=True)
class Utterance:
    id: str
    lang: str
    category: str
    text: str


def suite_path(lang: str, suites_dir: Path = SUITES_DIR, suite: str = "hardtext") -> Path:
    return suites_dir / f"{suite}-{lang}.jsonl"


def suite_hash(lang: str, suites_dir: Path = SUITES_DIR, suite: str = "hardtext") -> str:
    path = suite_path(lang, suites_dir, suite)
    if not path.exists():
        raise FileNotFoundError(f"no suite for language {lang!r}: {path}")
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_suite(
    lang: str, suites_dir: Path = SUITES_DIR, suite: str = "hardtext"
) -> list[Utterance]:
    path = suite_path(lang, suites_dir, suite)
    if not path.exists():
        raise FileNotFoundError(f"no suite for language {lang!r}: {path}")
    out = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        row = json.loads(line)
        if row["category"] not in CATEGORIES:
            raise ValueError(f"unknown category {row['category']!r} in {path}")
        out.append(
            Utterance(id=row["id"], lang=row["lang"], category=row["category"], text=row["text"])
        )
    return out


def available_languages(suites_dir: Path = SUITES_DIR) -> list[str]:
    return sorted(p.stem.removeprefix("hardtext-") for p in suites_dir.glob("hardtext-*.jsonl"))
