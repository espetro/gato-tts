#!/usr/bin/env python3
"""Generate the fixed feedback clips by driving the existing browser demo.

Start a static server for ops/hf_space, then run:

    python3 scripts/generate_clips.py http://127.0.0.1:7860 --out public/clips

The script intentionally uses the shipped demo path rather than a private synthesis
copy: the fixed clips are then the same audio a public user would hear. It writes
WAV files plus manifest.json with hashes, durations, voices, texts and model
revisions. Generation is stochastic because the vocoder is stochastic; the
manifest is the provenance record for the exact files that ship.
"""

import argparse
import base64
import hashlib
import io
import json
import os
import subprocess
import sys
import tempfile
import wave
from datetime import UTC, datetime
from pathlib import Path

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


def wav_info(data: bytes) -> tuple[str, float]:
    digest = hashlib.sha256(data).hexdigest()
    with wave.open(io.BytesIO(data), "rb") as w:
        seconds = w.getnframes() / w.getframerate()
        shape = (w.getframerate(), w.getsampwidth(), w.getnchannels())
    if shape != (24000, 2, 1):
        raise ValueError(f"expected 24000 Hz 16 bit mono WAV, got {shape}")
    return digest, seconds


def main() -> int:
    here = Path(__file__).resolve().parent
    ap = argparse.ArgumentParser()
    ap.add_argument("url")
    ap.add_argument("--config", type=Path, default=here.parent / "clips.config.json")
    ap.add_argument("--out", type=Path, default=here.parent / "public" / "clips")
    ap.add_argument("--browser", default="chrome")
    args = ap.parse_args()

    groups = json.loads(args.config.read_text(encoding="utf-8"))
    languages = json.loads(
        (here.parent.parent / "hf_space" / "languages.json").read_text(encoding="utf-8")
    )
    revisions = {
        lang["code"]: {"repo": lang["repo"], "revision": lang["revision"]}
        for lang in languages
    }
    args.out.mkdir(parents=True, exist_ok=True)
    manifest_languages = []
    failures = []

    with tempfile.TemporaryDirectory() as tmp:
        cli = ["playwright-cli", f"-s=gato-feedback-clips-{os.getpid()}"]

        def run(*cli_args: str) -> subprocess.CompletedProcess:
            return subprocess.run(
                [*cli, *cli_args], cwd=tmp, capture_output=True, text=True, timeout=600
            )

        try:
            opened = run("open", args.url, f"--browser={args.browser}")
            if opened.returncode or "### Error" in opened.stdout:
                raise SystemExit(
                    f"could not open the demo page:\n{opened.stdout}{opened.stderr}"
                )
            for group in groups:
                lang = group["lang"]
                entries = []
                for clip in group["clips"]:
                    payload = json.dumps(
                        {"code": lang, "voice": clip["voice"], "text": clip["text"]},
                        ensure_ascii=False,
                    )
                    script = SPEAK_JS.replace("ARGS", payload, 1)
                    Path(tmp, "speak.js").write_text(script, encoding="utf-8")
                    out = run("run-code", "--filename=speak.js").stdout
                    try:
                        result = json.JSONDecoder().raw_decode(
                            out.split("### Result", 1)[1].lstrip()
                        )[0]
                        if "error" in result:
                            raise RuntimeError(result["error"])
                        data = base64.b64decode(result["wav"])
                        digest, seconds = wav_info(data)
                    except Exception as error:
                        failures.append(f"{clip['id']}: {error}")
                        print(f"FAIL {clip['id']}: {error}", flush=True)
                        continue
                    filename = f"{clip['id']}.wav"
                    (args.out / filename).write_bytes(data)
                    entries.append(
                        {
                            **clip,
                            "file": f"clips/{filename}",
                            "sha256": digest,
                            "seconds": round(seconds, 3),
                            "model": revisions.get(lang),
                        }
                    )
                    print(f"ok   {clip['id']} {seconds:.2f}s {digest[:12]}", flush=True)
                manifest_languages.append({"lang": lang, "clips": entries})
        finally:
            run("close")

    manifest = {
        "generatedAt": datetime.now(UTC).isoformat(),
        "generator": "ops/feedback/scripts/generate_clips.py",
        "sourceDemo": "ops/hf_space",
        "note": "The vocoder is stochastic. These files are immutable feedback assets; regenerate only when intentionally changing the instrument.",
        "languages": manifest_languages,
    }
    (args.out / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    if failures:
        print(f"{len(failures)} clips failed", file=sys.stderr)
        return 1
    print(f"manifest written: {args.out / 'manifest.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
