#!/usr/bin/env python3
"""Generate fixed feedback clips through the local TTS service (server/tts.py).

Same provenance contract as generate_clips.py, but synthesises server-side so no
browser is needed. Start the service first:

    ../../.venv/bin/python server/tts.py &
    python3 scripts/generate_clips_server.py --out ../client/static/clips

Writes WAV files plus manifest.json with hashes, durations, voices, texts and
model revisions. Generation is stochastic; the manifest is the provenance
record for the exact files that ship.
"""

import argparse
import hashlib
import io
import json
import sys
import urllib.request
import wave
from datetime import UTC, datetime
from pathlib import Path

TTS_URL = "http://127.0.0.1:3011"


def synthesize(code: str, voice: str, text: str, base: str) -> bytes:
    request = urllib.request.Request(
        f"{base}/synthesize",
        data=json.dumps(
            {"code": code, "voice": voice, "text": text, "speed": 1.0}
        ).encode(),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=600) as response:
        if response.status != 200:
            raise RuntimeError(f"tts {response.status}: {response.read()[:200]!r}")
        return response.read()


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
    ap.add_argument("--config", type=Path, default=here.parent / "clips.config.json")
    ap.add_argument(
        "--out", type=Path, default=here.parent / "client" / "static" / "clips"
    )
    ap.add_argument("--tts-url", default=TTS_URL)
    ap.add_argument(
        "--langs",
        default="",
        help="comma-separated subset of config languages to generate",
    )
    args = ap.parse_args()

    groups = json.loads(args.config.read_text(encoding="utf-8"))
    if args.langs:
        wanted = {code.strip() for code in args.langs.split(",") if code.strip()}
        groups = [group for group in groups if group["lang"] in wanted]
    languages = json.loads(
        (here.parent / "server" / "languages.json").read_text(encoding="utf-8")
    )
    revisions = {
        lang["code"]: {"repo": lang["repo"], "revision": lang["revision"]}
        for lang in languages
    }
    args.out.mkdir(parents=True, exist_ok=True)
    manifest_languages = []
    failures = []

    for group in groups:
        lang = group["lang"]
        entries = []
        for clip in group["clips"]:
            try:
                data = synthesize(lang, clip["voice"], clip["text"], args.tts_url)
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

    # Merge into any existing manifest so regenerating a subset of languages
    # does not invalidate the hashes of clips that were not re-synthesised.
    manifest_path = args.out / "manifest.json"
    previous = {}
    if manifest_path.exists():
        try:
            previous = {
                group["lang"]: group
                for group in json.loads(manifest_path.read_text(encoding="utf-8")).get(
                    "languages", []
                )
            }
        except Exception:
            previous = {}
    for group in manifest_languages:
        previous[group["lang"]] = group

    manifest = {
        "generatedAt": datetime.now(UTC).isoformat(),
        "generator": "ops/feedback/scripts/generate_clips_server.py",
        "sourceDemo": "ops/feedback/server/tts.py",
        "note": "The vocoder is stochastic. These files are immutable feedback assets; regenerate only when intentionally changing the instrument.",
        "languages": [previous[lang] for lang in sorted(previous)],
    }
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    if failures:
        print(f"{len(failures)} clips failed", file=sys.stderr)
        return 1
    print(f"manifest written: {args.out / 'manifest.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
