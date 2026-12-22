"""Packaging contract for the decoder-probe kernel. No network, no Kaggle."""

from __future__ import annotations

import ast
import importlib.util
import subprocess
import sys
from pathlib import Path

OPS_DIR = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("decoder_probe_assemble", OPS_DIR / "assemble.py")
assemble = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(assemble)


def _embedded(kernel: str) -> dict[str, str]:
    for node in ast.parse(kernel).body:
        if isinstance(node, ast.Assign) and node.targets[0].id == "EMBEDDED_FILES":
            return ast.literal_eval(node.value)
    raise AssertionError("no EMBEDDED_FILES")


def test_metadata_requests_a_private_t4():
    meta = assemble.metadata_dict()
    assert meta["is_private"] and meta["enable_gpu"] and meta["enable_internet"]
    assert meta["machine_shape"] == "NvidiaTeslaT4"
    assert meta["id"].endswith("/tiny-tts-decoder-probe")


def test_build_is_fresh():
    assert (OPS_DIR / "build" / "kernel.py").read_text() == assemble.kernel_source()


def test_embedded_tree_imports_and_parses_the_kernel_argv(tmp_path):
    kernel = assemble.kernel_source()
    for name, content in _embedded(kernel).items():
        target = tmp_path / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content)
    argv = next(n for n in ast.parse(kernel).body
                if isinstance(n, ast.Assign) and n.targets[0].id == "PROBE_ARGV")
    flags = [e.value for e in argv.value.elts if isinstance(e, ast.Constant)][2:]
    flags = [f for f in flags if f not in ("--out", "--data")] + ["--out", "o"]
    script = (
        "from training import decoder_probe as d\n"
        "from ttseval.score import error_rate\n"
        "from ttseval.asr.faster_whisper_asr import FasterWhisperASR\n"
        f"d.parse_args({flags!r})\n"
        "for lang in ('en','es','fr','de'):\n"
        "    assert error_rate('a b', 'a b', lang) == 0\n"
    )
    subprocess.run([sys.executable, "-c", script], cwd=tmp_path, check=True,
                   env={"PYTHONPATH": str(tmp_path), "PATH": "/usr/bin:/bin"})
