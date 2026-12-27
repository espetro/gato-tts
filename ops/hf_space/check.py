#!/usr/bin/env python3
"""Drive a running copy of the demo page in a headless browser, for every language and voice.

    python3 check.py URL [--browser chrome|webkit|firefox | --config FILE] [--save DIR]

Needs playwright-cli on PATH. Exits non-zero unless every pair returns 24 kHz audio
that is not silent and has a plausible length. --save keeps the WAV files.
The languages and sentences come from the languages.json beside this file.
"""
import argparse
import base64
import io
import json
import math
import os
import subprocess
import sys
import tempfile
import wave
from array import array
from pathlib import Path

# The first visit downloads about 30 MB, so waits are generous.
SPEAK_JS = """async page => {
  const args = ARGS;
  await page.evaluate(() => { document.getElementById('toasts').replaceChildren(); document.getElementById('info').textContent = ''; });
  await page.selectOption('#language', args.code);
  await page.check('input[value="' + args.voice + '"]');
  await page.locator('#text').fill(args.text);
  await page.locator('#speak:enabled').click({timeout: 240000});
  await page.waitForFunction(() => document.getElementById('info').textContent.includes('of audio')
    || document.querySelector('.toast.error'), null, {timeout: 240000});
  const error = await page.locator('.toast.error span').allTextContents();
  if (error.length) return {error: error.join(' ')};
  return await page.evaluate(async () => {
    const bytes = new Uint8Array(await (await fetch(document.getElementById('audio').src)).arrayBuffer());
    let text = '';
    for (const b of bytes) text += String.fromCharCode(b);
    return {wav: btoa(text), ipa: document.getElementById('phonemes').value};
  });
}"""


def problem(data, text):
    """Why the WAV bytes are not acceptable for TEXT, or None, plus a summary."""
    with wave.open(io.BytesIO(data), "rb") as w:
        rate, width, channels, frames = w.getframerate(), w.getsampwidth(), w.getnchannels(), w.getnframes()
        raw = w.readframes(frames)
    if (rate, width, channels) != (24000, 2, 1):
        return f"expected 24000 Hz 16 bit mono, got {rate} Hz, {8 * width} bit, {channels} channels", ""
    samples = array("h", raw)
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
    ap = argparse.ArgumentParser()
    ap.add_argument("url")
    ap.add_argument("--browser", default="chrome")
    ap.add_argument("--save", type=Path)
    ap.add_argument("--config", type=Path, help="a playwright-cli config file, instead of --browser")
    a = ap.parse_args()
    languages = json.loads((Path(__file__).resolve().parent / "languages.json").read_text(encoding="utf-8"))
    if a.save:
        a.save.mkdir(parents=True, exist_ok=True)
    failed = total = 0
    with tempfile.TemporaryDirectory() as tmp:
        cli = ["playwright-cli", f"-s=gato-check-{os.getpid()}"]

        def run(*args):
            return subprocess.run([*cli, *args], cwd=tmp, capture_output=True, text=True, timeout=600)

        choice = f"--config={a.config.resolve()}" if a.config else f"--browser={a.browser}"
        try:
            opened = run("open", a.url, choice)
            if opened.returncode or "### Error" in opened.stdout:
                raise SystemExit(f"could not open the page:\n{opened.stdout}{opened.stderr}")
            for lang in languages:
                text = lang["examples"][0]
                for voice in ("female", "male"):
                    total += 1
                    args = json.dumps({"code": lang["code"], "voice": voice, "text": text})
                    script = SPEAK_JS.replace("ARGS", args, 1)
                    Path(tmp, "speak.js").write_text(script, encoding="utf-8")
                    out = run("run-code", "--filename=speak.js").stdout
                    try:
                        result = json.JSONDecoder().raw_decode(out.split("### Result", 1)[1].lstrip())[0]
                        if "error" in result:
                            why, summary = result["error"], ""
                        else:
                            data = base64.b64decode(result["wav"])
                            why, summary = problem(data, text)
                            if not why and not result["ipa"].strip():
                                why = "no phonemes"
                            if a.save:
                                (a.save / f"{lang['code']}-{voice}.wav").write_bytes(data)
                    except (IndexError, ValueError, wave.Error) as error:
                        why, summary = f"{type(error).__name__}: {out[:600]}", ""
                    failed += bool(why)
                    print(f"{'FAIL' if why else 'ok  '} {lang['code']} {voice:6} {summary} {why or ''}".rstrip(), flush=True)
        finally:
            run("close")
    print(f"{total - failed} of {total} passed")
    sys.exit(1 if failed or not total else 0)


if __name__ == "__main__":
    main()
