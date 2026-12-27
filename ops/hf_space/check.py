#!/usr/bin/env python3
# /// script
# requires-python = ">=3.10"
# dependencies = ["gradio_client==2.7.2"]
# ///
"""Ask a running copy of the demo for audio in every language and voice.

    uv run check.py URL

Exits non-zero unless every call returns 24 kHz audio that is not silent and has a
plausible length. The languages and sentences come from the app.py beside this file.
"""
import ast
import math
import sys
import wave
from array import array
from pathlib import Path

from gradio_client import Client


def languages():
    tree = ast.parse((Path(__file__).resolve().parent / "app.py").read_text(encoding="utf-8"))
    for node in tree.body:
        if isinstance(node, ast.Assign) and getattr(node.targets[0], "id", None) == "LANGUAGES":
            return ast.literal_eval(node.value)
    raise SystemExit("app.py has no LANGUAGES list")


def problem(path, text):
    """Why the audio at PATH is not acceptable for TEXT, or None, plus a summary."""
    with wave.open(path, "rb") as w:
        rate, width, channels, frames = w.getframerate(), w.getsampwidth(), w.getnchannels(), w.getnframes()
        data = w.readframes(frames)
    if (rate, width, channels) != (24000, 2, 1):
        return f"expected 24000 Hz 16 bit mono, got {rate} Hz, {8 * width} bit, {channels} channels", ""
    samples = array("h", data)
    if sys.byteorder == "big":
        samples.byteswap()
    seconds = len(samples) / rate
    rms = math.sqrt(sum(s * s for s in samples) / max(1, len(samples))) / 32768
    summary = f"{seconds:.2f} s, rms {rms:.3f}"
    if rms < 0.01:
        return "silent", summary
    # Speech runs at roughly 15 characters a second; allow about twice as fast or slow.
    low, high = len(text) * 0.035, len(text) * 0.14 + 1
    if not low <= seconds <= high:
        return f"length outside {low:.1f} to {high:.1f} s", summary
    return None, summary


def main():
    if len(sys.argv) != 2:
        raise SystemExit("usage: check.py URL")
    client = Client(sys.argv[1], verbose=False)
    failed = total = 0
    for lang in languages():
        text = lang["examples"][0]
        for voice in ("female", "male"):
            total += 1
            try:
                audio, _, ipa = client.predict(lang["code"], voice, text, 1.0, api_name="/speak")
                why, summary = problem(audio, text)
                if not why and not ipa.strip():
                    why = "no phonemes"
            except Exception as error:  # report every language, do not stop at the first
                why, summary = f"{type(error).__name__}: {error}", ""
            failed += bool(why)
            print(f"{'FAIL' if why else 'ok  '} {lang['code']} {voice:6} {summary} {why or ''}".rstrip())
    print(f"{total - failed} of {total} passed")
    sys.exit(1 if failed or not total else 0)


if __name__ == "__main__":
    main()
