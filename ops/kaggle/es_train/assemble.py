"""Assemble the Kaggle first-shard es fine-tune kernel.

Packaging only: this script builds a kernel directory (kernel.py +
kernel-metadata.json) that the coordinator pushes with the `kaggle` CLI
after user confirmation. Nothing here pushes or runs remotely.

Shape: a mirror of the pilot packaging (ops/kaggle/pilot/assemble.py) with
the section-7 training stage swapped in
(docs/research/2026-12-22-distillation-pipeline-design.md section 7):
same-language fine-tune of the released Spanish pocket-tts weights on the
mls-es shard, driven by the training glue's es-finetune preset
(training/pocket.py build_es_finetune_args). The kernel is self-contained:
tiny-tts training modules are embedded at assembly time and overlaid onto
the pinned pocket-tts fork inside the kernel (the fork owns the `training`
package name upstream; see training/pocket.py).
"""

from __future__ import annotations

import argparse
import ast
import json
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
ES_DIR = Path(__file__).resolve().parent
KERNEL_SLUG = "tiny-tts-es-train"
KERNEL_ID = f"joqsocjoq/{KERNEL_SLUG}"

# Training modules embedded into the kernel and overlaid onto the fork.
# Order matters only for readability; all land in the fork's training/ package.
EMBEDDED_MODULES = [
    "__init__.py",
    "pilot.py",
    "pocket.py",
    "dtypesel.py",
    "checkpoint.py",
    "tinymodel.py",
    "shardprep.py",
]


def read_module_sources() -> dict[str, str]:
    sources: dict[str, str] = {}
    for name in EMBEDDED_MODULES:
        sources[name] = (REPO_ROOT / "training" / name).read_text()
    return sources


def metadata_dict() -> dict:
    return {
        "id": KERNEL_ID,
        "title": "tiny-tts es train",  # slug must exactly resolve to the metadata id or first-creation 400s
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
    template = (ES_DIR / "kernel_template.py").read_text()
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
    parser.add_argument("--out", default=str(ES_DIR / "build"),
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
