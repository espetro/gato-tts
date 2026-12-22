"""CPU kernel: download MLS Spanish, build a provenance-stamped 320-clip shard.

Proof kernel for the multilingual shard pipeline
(docs/research/2026-12-22-multilingual-data-plan.md). CPU-only, no GPU quota,
no dataset inputs: the corpus comes from Mozilla-free anonymous HTTPS
(dl.fbaipublicfiles.com, OpenSLR-94 MLS Spanish, CC-BY-4.0).

Kaggle layout facts (docs/research/2026-12-22-kaggle-plumbing.md): stdout is a
JSONL log stream, so every artifact goes to files under /kaggle/working and
stdout carries only coarse `MARK` lines the poller can grep.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

WORKING = Path("/kaggle/working")
if not WORKING.exists():  # local dry run
    WORKING = Path("build/local-run").resolve()

CORPUS = "mls"  # registry key in the embedded shardprep module
LANG = "es"
LIMIT = 320
SEED = 0

EMBEDDED_FILES = __EMBEDDED_SHARDPREP__


def mark(step: str, **fields) -> None:
    print("MARK " + json.dumps({"step": step, "t": round(time.time(), 3), **fields}),
          flush=True)


def ensure_deps() -> None:
    for package in ("soundfile", "mutagen"):
        if subprocess.run(
            [sys.executable, "-c", f"import {package}"],
            capture_output=True,
        ).returncode != 0:
            subprocess.run(
                [sys.executable, "-m", "pip", "install", "-q", package], check=True
            )
    mark("deps_ready")


def main() -> None:
    WORKING.mkdir(parents=True, exist_ok=True)
    for name, content in EMBEDDED_FILES.items():
        target = WORKING / name
        target.write_text(content)
    sys.path.insert(0, str(WORKING))
    import shardprep

    spec = shardprep.get_spec(CORPUS, LANG)
    mark("spec", corpus=spec.corpus_name(), license=spec.license, url=spec.url)

    ensure_deps()

    def progress(message: str) -> None:
        mark("progress", message=message[:200])

    result = shardprep.build_shard_streaming(
        spec, WORKING / "shard", limit=LIMIT, seed=SEED, on_progress=progress
    )
    # the multi-GB corpus copy is a build input, not a product: keep it out of
    # the kernel output or harvesting downloads 14-29 GB of dead weight.
    (WORKING / "shard" / "corpus.tar.gz").unlink(missing_ok=True)
    manifest = Path(result["manifest"])
    rows = [json.loads(line) for line in manifest.read_text().splitlines()]
    summary = {
        "spec": spec.corpus_name(),
        "license": spec.license,
        "clips": len(rows),
        "seed": SEED,
        "min_duration": min(r["duration"] for r in rows),
        "max_duration": max(r["duration"] for r in rows),
        "sample_transcripts": [r["transcript"][:80] for r in rows[:5]],
        "manifest": str(manifest),
        "provenance": str(manifest.with_name("shard_manifest.provenance.json")),
    }
    (WORKING / "run_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")
    mark("done", clips=summary["clips"], min_d=summary["min_duration"], max_d=summary["max_duration"])


if __name__ == "__main__":
    main()
