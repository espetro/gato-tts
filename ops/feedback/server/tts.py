#!/usr/bin/env python3
"""Local TTS service for the feedback app.

Mirrors ops/hf_space/public/vendor/worker.js: per-language ONNX sessions are
loaded lazily from the pinned Hugging Face repos, text is phonemised by each
repo's own g2p files (via gato_glue.py), and audio is returned as 24 kHz mono
16-bit WAV. Sessions stay warm and are evicted after TTS_IDLE_TTL seconds.

Env:
  PORT            listen port (default 3011)
  HOST            bind address (default 127.0.0.1)
  TTS_CACHE       directory for repo files (default ./tts-cache)
  TTS_IDLE_TTL    seconds an idle language stays loaded (default 900)
  GATO_HOME       g2p root passed to gato_glue (default <TTS_CACHE>/gato)

Run with the project venv python (needs onnxruntime + numpy).
"""

import io
import json
import os
import sys
import threading
import time
import urllib.parse
import urllib.request
import wave
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
CACHE = Path(os.environ.get("TTS_CACHE", HERE / "tts-cache"))
GATO_HOME = Path(os.environ.get("GATO_HOME", CACHE / "gato"))
os.environ["GATO_HOME"] = str(GATO_HOME)
sys.path.insert(0, str(HERE))
import gato_glue  # noqa: E402
import onnxruntime as ort  # noqa: E402

PORT = int(os.environ.get("PORT", "3011"))
HOST = os.environ.get("HOST", "127.0.0.1")
IDLE_TTL = float(os.environ.get("TTS_IDLE_TTL", "900"))

RATE = 24000
FRAME = 600
PAUSE = 3600
HF = "https://huggingface.co/{repo}/resolve/{revision}/{path}"

LANGUAGES = json.loads((HERE / "languages.json").read_text())
BY_CODE = {lang["code"]: lang for lang in LANGUAGES}
FILES = ["model.onnx", "model.json", "voices.npz", "g2p/phonemes.py"]


def lang_dir(code: str) -> Path:
    return GATO_HOME / code


def ensure_files(code: str) -> None:
    lang = BY_CODE[code]
    base = lang_dir(code)
    paths = FILES + [f"g2p/ipa_{code}.py"]
    for path in paths:
        target = base / path
        if target.exists():
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        url = HF.format(repo=lang["repo"], revision=lang["revision"], path=path)
        tmp = target.with_suffix(target.suffix + ".part")
        with (
            urllib.request.urlopen(url, timeout=120) as response,
            open(tmp, "wb") as out,
        ):
            while chunk := response.read(1 << 20):
                out.write(chunk)
        tmp.replace(target)


class Language:
    def __init__(self, code: str) -> None:
        self.code = code
        self.session = None
        self.voices = None
        self.vocab = None
        self.lock = threading.Lock()
        self.last_used = time.monotonic()

    def load(self):
        ensure_files(self.code)
        base = lang_dir(self.code)
        gato_glue.load(self.code)
        if self.session is None:
            model = base / "model.onnx"
            self.session = ort.InferenceSession(
                str(model), providers=["CPUExecutionProvider"]
            )
            info = json.loads((base / "model.json").read_text())
            self.vocab = json.dumps(info["vocab"])
            self.voices = np.load(base / "voices.npz")
        self.last_used = time.monotonic()

    def unload(self):
        self.session = None
        self.voices = None
        self.vocab = None


_languages = {}
_languages_lock = threading.Lock()
_sweep_stop = threading.Event()


def get_language(code):
    with _languages_lock:
        lang = _languages.get(code)
        if lang is None:
            lang = Language(code)
            _languages[code] = lang
        return lang


def sweep():
    while not _sweep_stop.wait(60):
        now = time.monotonic()
        with _languages_lock:
            for code, lang in list(_languages.items()):
                if lang.session is not None and now - lang.last_used > IDLE_TTL:
                    with lang.lock:
                        lang.unload()


def synthesize(code, voice, text, speed):
    lang = get_language(code)
    with lang.lock:
        lang.load()
        name = BY_CODE[code]["name"]
        plan = json.loads(gato_glue.plan(code, name, lang.vocab, text))
        if "error" in plan:
            return None, plan["error"], None, None
        style = lang.voices[voice].astype(np.float32)
        pieces = []
        for ids in plan["parts"]:
            inputs = {
                "input_ids": np.array([ids], dtype=np.int64),
                "style": style.reshape((1, *style.shape)),
                "speed": np.array([speed], dtype=np.float32),
            }
            x, d = lang.session.run(None, inputs)
            audio = np.asarray(x, dtype=np.float32).reshape(-1)
            durations = np.asarray(d, dtype=np.float32).reshape(-1)
            silence = max(0.0, float(durations[-1]) - 1.0) * FRAME
            end = max(0, len(audio) - int(round(silence)))
            piece = np.clip(audio[:end], -1.0, 1.0)
            if pieces:
                pieces.append(np.zeros(PAUSE, dtype=np.float32))
            pieces.append(piece)
        pcm = np.concatenate(pieces) if pieces else np.zeros(0, dtype=np.float32)
        samples = (pcm * 32767).astype(np.int16)
        return samples, None, plan.get("ipa"), plan.get("warning")


def wav_bytes(samples):
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(RATE)
        w.writeframes(samples.tobytes())
    return buf.getvalue()


class Handler(BaseHTTPRequestHandler):
    def log_message(self, format: str, *args) -> None:
        return

    def _send(self, status, body=b"", ctype="application/json", headers=None):
        self.send_response(status)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        for key, value in (headers or {}).items():
            self.send_header(key, value)
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)

    def do_GET(self):
        if self.path == "/health":
            return self._send(200, b'{"ok":true,"service":"gato-tts"}')
        return self._send(404, b'{"ok":false,"error":"not_found"}')

    def do_POST(self):
        if self.path != "/synthesize":
            return self._send(404, b'{"ok":false,"error":"not_found"}')
        try:
            length = int(self.headers.get("Content-Length") or 0)
            body = json.loads(self.rfile.read(min(length, 1 << 20)) or b"{}")
        except Exception:
            return self._send(400, b'{"ok":false,"error":"invalid_json"}')
        code = str(body.get("code") or "")
        voice = str(body.get("voice") or "")
        text = str(body.get("text") or "").strip()
        try:
            speed = float(body.get("speed") or 1)
        except (TypeError, ValueError):
            speed = 1.0
        if code not in BY_CODE:
            return self._send(400, b'{"ok":false,"error":"unknown_language"}')
        if voice not in ("female", "male"):
            return self._send(400, b'{"ok":false,"error":"bad_voice"}')
        if not text or len(text) > 500:
            return self._send(400, b'{"ok":false,"error":"bad_text"}')
        speed = min(2.0, max(0.5, speed))
        started = time.monotonic()
        try:
            samples, error, ipa, warning = synthesize(code, voice, text, speed)
        except Exception as exc:  # surface as 500 with detail for debugging
            return self._send(
                500, json.dumps({"ok": False, "error": str(exc)}).encode()
            )
        took_ms = int((time.monotonic() - started) * 1000)
        if error:
            return self._send(422, json.dumps({"ok": False, "error": error}).encode())
        audio = wav_bytes(samples)
        headers = {
            "X-Tts-Seconds": f"{len(samples) / RATE:.3f}",
            "X-Tts-Ms": str(took_ms),
        }
        if ipa:
            headers["X-Tts-Ipa"] = urllib.parse.quote(ipa)
        if warning:
            headers["X-Tts-Warning"] = urllib.parse.quote(warning)
        return self._send(200, audio, "audio/wav", headers)


def main():
    threading.Thread(target=sweep, daemon=True).start()
    server = ThreadingHTTPServer((HOST, PORT), Handler)
    print(
        f"tts service on http://{HOST}:{PORT} cache={CACHE} ttl={IDLE_TTL}s", flush=True
    )
    server.serve_forever()


if __name__ == "__main__":
    main()
