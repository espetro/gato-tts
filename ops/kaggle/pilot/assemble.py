"""Assemble the Kaggle training-pilot kernel.

Packaging only: this script builds a kernel directory (kernel.py +
kernel-metadata.json) that the coordinator pushes with the `kaggle` CLI
after user confirmation. Nothing here pushes or runs remotely.

Layout facts it encodes (docs/research/2026-12-22-kaggle-plumbing.md):

- Script kernels: stdout/stderr land ONLY in the .log JSONL stream
  (`{"stream_name", "time", "data"}` per line), so the kernel writes every
  measurement to files under /kaggle/working and keeps stdout to coarse
  markers the poller can grep.
- GPU: `enable_gpu: true` + `machine_shape: "NvidiaTeslaT4"`; the plumbing
  probe warns machine_shape can be silently dropped, so kernel.py re-asserts
  a real GPU at runtime (the pilot's own GPU assertion exits 2 on CPU).
- Internet works with `enable_internet: true` (pypi + huggingface.co
  verified from the probe kernel).

The kernel is self-contained: tiny-tts training modules are embedded at
assembly time from this repo and overlaid onto the pinned pocket-tts fork
inside the kernel (the fork owns the `training` package name upstream, so
the overlay keeps upstream absolute imports working; see
training/pocket.py).
"""

from __future__ import annotations

import argparse
import ast
import json
import shutil
import subprocess
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
PILOT_DIR = Path(__file__).resolve().parent
KERNEL_SLUG = "tiny-tts-training-pilot"
KERNEL_ID = f"joqsocjoq/{KERNEL_SLUG}"

# Training modules embedded into the kernel and overlaid onto the fork.
# Order matters only for readability; all land in the fork's training/ package.
EMBEDDED_MODULES = [
    "__init__.py",
    "pilot.py",
    "pocket.py",
    "resumable.py",
    "dtypesel.py",
    "checkpoint.py",
    "tinymodel.py",
    "shardprep.py",
]

FOR_DEPS = [
    "numpy>=2",
    "pydantic",
    "sentencepiece",
    "tokenizers",
    "safetensors",
    "einops",
    "scipy",
    "soundfile",
    "sphn",
    "huggingface_hub",
    "requests",
    "typing_extensions",
    "typer",
    "fastapi",
    "uvicorn",
    "python-multipart",
]


def read_module_sources() -> dict[str, str]:
    """Read embedded module sources from git HEAD — not the working tree.

    The committed build/ dir is the pushed artifact; embedding uncommitted
    edits would ship unreviewed code and break the build-freshness
    invariant. Commit the training change first, then re-assemble.
    """
    sources: dict[str, str] = {}
    for name in EMBEDDED_MODULES:
        result = subprocess.run(
            ["git", "-C", str(REPO_ROOT), "show", f"HEAD:training/{name}"],
            capture_output=True, text=True, check=True)
        sources[name] = result.stdout
    return sources


def metadata_dict() -> dict:
    return {
        "id": KERNEL_ID,
        "title": "tiny-tts training pilot (measured, do not edit by hand)",
        "code_file": "kernel.py",
        "language": "python",
        "kernel_type": "script",
        "is_private": True,
        "enable_gpu": True,
        "machine_shape": "NvidiaTeslaT4",
        "enable_internet": True,
        "enable_tpu": False,
        "dataset_sources": [],
        "kernel_sources": [],
        "model_sources": [],
    }


def kernel_source() -> str:
    template = (PILOT_DIR / "kernel_template.py").read_text()
    sources = read_module_sources()
    marker = "__EMBEDDED_TRAINING_MODULES__"
    if marker not in template:
        raise RuntimeError(f"template is missing {marker}")
    return template.replace(marker, repr(sources))


def assemble(destination: Path) -> dict:
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=True)
    kernel = kernel_source()
    ast.parse(kernel)  # assembly-time syntax check of the rendered kernel
    (destination / "kernel.py").write_text(kernel)
    (destination / "kernel-metadata.json").write_text(
        json.dumps(metadata_dict(), indent=2) + "\n"
    )
    return {"kernel_dir": str(destination), "kernel_bytes": len(kernel),
            "embedded": list(read_module_sources())}


def push_command(kernel_dir: Path) -> str:
    return (
        f"cd {kernel_dir} && set -a && . {REPO_ROOT}/.env && set +a && "
        f"unset KAGGLE_KEY && kaggle kernels push -p ."
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default=str(PILOT_DIR / "build"),
                        help="kernel directory to assemble into")
    parser.add_argument("--dry-run", action="store_true",
                        help="print the exact kernel.py, metadata and push command; write nothing")
    args = parser.parse_args(argv)

    if args.dry_run:
        print("=== kernel.py (exact contents) ===")
        print(kernel_source())
        print("=== kernel-metadata.json ===")
        print(json.dumps(metadata_dict(), indent=2))
        print("=== push command (run manually after user confirmation) ===")
        print(push_command(Path(args.out)))
        return 0

    result = assemble(args.out)
    print(json.dumps(result, indent=2))
    print("\npush when cleared:")
    print(f"  {push_command(Path(args.out))}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
