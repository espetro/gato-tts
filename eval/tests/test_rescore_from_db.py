"""`rescore --from-db`: run order, idempotence, and what the gate ends up seeing."""

from __future__ import annotations

from ttseval.cli import main
from ttseval.report import ResultRow, append_row, load_rows
from ttseval.rescore import rescore_from_db

SPOKEN, DIGITS = "dos mil", "2000"


def _row(run_id, ts, hypothesis, version="v4", value=1.0, metric="wer/faster-whisper-small"):
    return ResultRow(
        kind="utterance", run_id=run_id, timestamp=ts, model="piper", lang="es",
        utterance_id="es-numbers-001", category="numbers", metric=metric, value=value,
        extra={"reference": DIGITS, "hypothesis": hypothesis, "rtf": 0.5, "normalization_version": version},
    )


def _current(db, version="v5"):
    """The row the gate would keep: newest timestamp, any run."""
    rows = [
        r for r in load_rows(db)
        if r["kind"] == "utterance" and r["extra"]["normalization_version"] == version
    ]
    return max(enumerate(rows), key=lambda p: (p[1]["timestamp"], p[0]))[1]


def test_newest_run_stays_current_regardless_of_file_order(tmp_path):
    db = tmp_path / "results.jsonl"
    # the newer run is stored first
    append_row(_row("new", 200.0, "dos mil"), db)
    append_row(_row("old", 100.0, "tres mil"), db)
    summary = rescore_from_db("v5", db=db)
    assert summary["utterance_rows"] == 2
    assert _current(db)["run_id"] == "new"
    assert _current(db)["value"] == 0.0
    assert _current(db)["extra"]["rescored_from_version"] == "v4"
    assert _current(db)["extra"]["rtf"] == 0.5


def test_late_ingest_of_an_old_run_does_not_make_it_current(tmp_path):
    db = tmp_path / "results.jsonl"
    append_row(_row("old", 100.0, "tres mil"), db)
    append_row(_row("new", 200.0, "dos mil"), db)
    # a second lane row for the old run arrives after the newer run
    append_row(_row("old", 300.0, "tres mil"), db)
    rescore_from_db("v5", db=db)
    assert _current(db)["run_id"] == "new"


def test_existing_target_rows_of_a_later_run_are_reasserted(tmp_path):
    db = tmp_path / "results.jsonl"
    append_row(_row("old", 100.0, "tres mil"), db)
    append_row(_row("new", 200.0, "dos mil", version="v5", value=0.0), db)
    summary = rescore_from_db("v5", db=db)
    assert (summary["utterance_rows"], summary["reasserted_rows"]) == (1, 1)
    assert _current(db)["run_id"] == "new"


def test_second_run_is_a_no_op_and_old_rows_are_untouched(tmp_path):
    db = tmp_path / "results.jsonl"
    append_row(_row("old", 100.0, "dos mil"), db)
    before = db.read_text(encoding="utf-8")
    rescore_from_db("v5", db=db)
    after = db.read_text(encoding="utf-8")
    assert after.startswith(before)
    assert rescore_from_db("v5", db=db)["utterance_rows"] == 0
    assert db.read_text(encoding="utf-8") == after
    aggregates = [r for r in load_rows(db) if r["kind"] == "aggregate"]
    assert sorted(r["extra"]["scope"] for r in aggregates) == ["category", "language"]
    assert all(r["value"] == 0.0 and r["extra"]["rescored_from_version"] == "v4" for r in aggregates)


def test_dry_run_writes_nothing(tmp_path, capsys):
    db = tmp_path / "results.jsonl"
    append_row(_row("old", 100.0, "dos mil"), db)
    before = db.read_text(encoding="utf-8")
    assert main(["rescore", "--from-db", "--dry-run", "--db", str(db), "--normalization-version", "v5"]) == 0
    assert db.read_text(encoding="utf-8") == before
    assert "1.0000 -> 0.0000 (n=1, changed=1)" in capsys.readouterr().out
