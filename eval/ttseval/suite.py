"""Hard-text evaluation suites.

Suites are versioned JSONL files, one utterance per line:
{"id": "en-numbers-001", "lang": "en", "category": "numbers", "text": "..."}

Categories are deliberate adversarial classes: numbers, dates, currency,
ordinals, urls, emails, phones, abbreviations, homographs, names, longform,
punctuation, codemix. A regression in any single category blocks shipping,
whatever the average says.
"""

from __future__ import annotations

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
)


@dataclass(frozen=True)
class Utterance:
    id: str
    lang: str
    category: str
    text: str


def load_suite(lang: str, suites_dir: Path = SUITES_DIR) -> list[Utterance]:
    path = suites_dir / f"hardtext-{lang}.jsonl"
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
