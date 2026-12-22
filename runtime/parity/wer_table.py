"""Per-utterance WER comparison across harness runs (reads eval/runs/<id>/manifest.jsonl, written by `ttseval matrix`).
usage: wer_table.py <baseline-run-id> <run-id>..."""
import json
import sys
from pathlib import Path

RUNS = Path(__file__).resolve().parents[2] / "eval/runs"


def load(run):
    out = {}
    for line in (RUNS / run / "manifest.jsonl").read_text().splitlines():
        x = json.loads(line)
        out[x["utterance_id"]] = x["transcriptions"][0]
    return out


def main(base, *others):
    b = load(base)
    bw = {k: v["value"] if "value" in v else v.get("wer") for k, v in b.items()}
    first = next(iter(b.values()))
    key = next(k for k in first if k in ("wer", "error_rate", "value", "score"))
    rows = [("run", "mean WER", "utterances with different WER vs " + base, "max |dWER|", "identical hypotheses")]
    for r in (base, *others):
        o = load(r)
        d = [abs(o[k][key] - b[k][key]) for k in b]
        same = sum(o[k]["hypothesis"] == b[k]["hypothesis"] for k in b)
        rows.append((r, f"{sum(v[key] for v in o.values())/len(o):.4f}", f"{sum(x > 1e-9 for x in d)}/{len(d)}", f"{max(d):.4f}", f"{same}/{len(d)}"))
    for row in rows:
        print("| " + " | ".join(row) + " |")


if __name__ == "__main__":
    main(*sys.argv[1:])
