"""Experiment database: append-only JSONL.

Every scored result is one JSON object per line. The file is the single
source of truth for comparisons, cost accounting and the agentic search
loop that reads it later. Nothing is ever rewritten; corrections are new
rows that supersede old ones by timestamp.
"""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

EVAL_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DB = EVAL_ROOT / "db" / "results.jsonl"
DEFAULT_RUNS_DIR = EVAL_ROOT / "runs"


@dataclass
class ResultRow:
    kind: str  # "utterance", "aggregate", "benchmark", "cost"
    model: str
    lang: str
    run_id: str | None = None
    timestamp: float = field(default_factory=time.time)
    utterance_id: str | None = None
    category: str | None = None
    metric: str | None = None
    value: float | None = None
    runtime: str | None = None
    hardware: str | None = None
    checkpoint: str | None = None
    quantization: str | None = None
    seed: int | None = None
    extra: dict = field(default_factory=dict)

    def clean(self) -> dict:
        return {k: v for k, v in asdict(self).items() if v is not None and v != {}}


def append_row(row: ResultRow, db: Path = DEFAULT_DB) -> None:
    db.parent.mkdir(parents=True, exist_ok=True)
    with db.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row.clean(), ensure_ascii=False) + "\n")


def load_rows(db: Path = DEFAULT_DB) -> list[dict]:
    if not db.exists():
        return []
    return [json.loads(line) for line in db.read_text(encoding="utf-8").splitlines() if line.strip()]
