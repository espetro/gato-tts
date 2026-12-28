#!/usr/bin/env python3
"""Run the control-response probe against a released pack.

    python -m ttseval.control_runner --pack ca --out eval/ttseval/control/ca.json

The probe answers whether the controls a pack exposes actually move the
speech. It sweeps the prosody half of the style vector, the timbre half and
the speed scalar, and records what moves at each point.

The result is a table, not a verdict. A control that moves nothing is a
finding about the model, and a control that moves something outside the
human range is a finding too.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from ttseval.control import classify, summarize, sweep, to_json
from ttseval.naturalness import load_reference
from ttseval.synth.pack_adapter import PackSynth, _pack_root


def run(pack: str, text: str, voice: str | None, reference_path: Path | None) -> dict:
    root = _pack_root()
    candidate = Path(pack).expanduser()
    pack_dir = candidate if candidate.exists() else root / pack
    synth = PackSynth(pack_dir, voice=voice)

    voices = list(synth._voices)
    base_voice = synth._voice
    other_voice = next((v for v in voices if v != base_voice), None)
    if other_voice is None:
        raise SystemExit(f"pack {pack_dir.name} has only one voice, nothing to sweep against")

    style = synth._voices[base_voice]
    other_style = synth._voices[other_voice]

    def speak(moved_style, speed: float = 1.0):
        return synth.speak(text, voice=base_voice, style=moved_style, speed=speed)

    points = sweep(speak, style, other_style, synth.sample_rate)
    table = summarize(points)

    reference = None
    if reference_path and reference_path.exists():
        ref = load_reference(reference_path)
        reference = {
            name: {"min": stats["min"], "max": stats["max"]}
            for name, stats in ref.values.items()
        }

    labels = classify(points, table, reference)
    data = to_json(points, reference)
    data.update(
        {
            "pack": pack_dir.name,
            "lang": synth.lang,
            "voice": base_voice,
            "other_voice": other_voice,
            "text": text,
            "reference": str(reference_path) if reference_path else None,
        }
    )
    data["labels"] = labels
    return data


def _default_text(lang: str) -> str | None:
    """The pack's own example sentence, so the sweep speaks what the pack claims to speak."""
    meta = Path(__file__).resolve().parents[2] / "ops" / "pico" / "release" / f"{lang}.json"
    if not meta.exists():
        return None
    examples = json.loads(meta.read_text(encoding="utf-8")).get("examples") or []
    return examples[0] if examples else None


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--pack", required=True, help="pack language or directory")
    ap.add_argument("--text", help="the sentence to sweep; defaults to the pack's own example")
    ap.add_argument("--voice")
    ap.add_argument("--reference", type=Path, help="reference distribution JSON, for the in-range label")
    ap.add_argument("--out", type=Path)
    a = ap.parse_args(argv)

    text = a.text
    if not text:
        lang = a.pack if not Path(a.pack).expanduser().exists() else Path(a.pack).name
        text = _default_text(lang)
        if not text:
            raise SystemExit("no example text found for this pack; pass --text")
        print(f"using the pack's own example text: {text!r}")

    data = run(a.pack, text, a.voice, a.reference)
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
        print(f"written: {a.out}")

    print(f"\npack {data['pack']} ({data['lang']}), voice {data['voice']}")
    print("control response, the full range of each measurement across the sweep:")
    names = sorted({n for moves in data["response"].values() for n in moves})
    print(f"{'control':10s} " + " ".join(f"{n:>10s}" for n in names) + "   label")
    for control, moves in data["response"].items():
        print(
            f"{control:10s} "
            + " ".join(f"{moves.get(n, 0.0):10.4f}" for n in names)
            + f"   {data['labels'].get(control, '?')}"
        )
    for control, cases in data.get("out_of_range", {}).items():
        print(f"  {control} left the human range on:")
        for case in cases:
            print(
                f"    {case['measurement']:12s} swept {case['swept'][0]:8.2f}..{case['swept'][1]:8.2f}"
                f"   human {case['human'][0]:8.2f}..{case['human'][1]:8.2f}"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
