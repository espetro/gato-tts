#!/usr/bin/env python3
"""Serve a listener instrument, and score the sessions that come back.

    python -m ttseval.listener_serve --lang ca
    python -m ttseval.listener_serve --score

The serving half exists because the page has to be served over HTTP for it
to work on a phone: some browsers restrict local file access, and a listener
who cannot load the page produces no session at all. It binds to the local
network and prints both a loopback URL and a LAN URL, and it serves nothing
outside the one instrument directory.

The scoring half is a thin wrapper over `ttseval.listener_analysis`, which
is where the verdict is produced. This module does no scoring of its own, so
there is one place where a preference becomes a number and it is the place
that has been reviewed.

It serves the instrument directory as it is on disk and never writes to it.
"""

from __future__ import annotations

import argparse
import functools
import http.server
import socket
import socketserver
import sys
from pathlib import Path

from ttseval.listener_analysis import main as analysis_main

REPO = Path(__file__).resolve().parents[2]
DEFAULT_ROOT = REPO / "eval" / "ttseval" / "listener"
LANGS = ("ca", "gl", "pl")

TYPES = {
    ".html": "text/html; charset=utf-8",
    ".wav": "audio/wav",
    ".json": "application/json",
    ".js": "text/javascript",
    ".css": "text/css",
}


class InstrumentHandler(http.server.SimpleHTTPRequestHandler):
    """Serve one instrument directory and nothing else."""

    def __init__(self, *args, directory: str, **kwargs):
        super().__init__(*args, directory=directory, **kwargs)

    def end_headers(self):
        # The clips must not be cached between a listener's own reloads, and
        # a stale cached clip would be a clip the answer cannot be checked
        # against.
        self.send_header("Cache-Control", "no-store")
        super().end_headers()

    def log_message(self, fmt, *args):  # noqa: A003 - the base class names it this
        # One line per request, so a session that misbehaves leaves a trace.
        sys.stderr.write(f"{self.address_string()} {fmt % args}\n")


def lan_address() -> str:
    """The address other devices on the same network can reach."""
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect(("192.0.2.1", 1))  # a reserved address, never routed
            return s.getsockname()[0]
    except OSError:
        return "127.0.0.1"


def serve(lang: str, root: Path, port: int) -> int:
    instrument = root / lang
    if not (instrument / "page.html").exists():
        raise SystemExit(f"no instrument for {lang} at {instrument}")
    clips = list((instrument / "clips").glob("*.wav"))
    if len(clips) != 40:
        raise SystemExit(
            f"{instrument} has {len(clips)} clip files, expected 40. "
            f"The instrument is incomplete, do not run a session on it."
        )

    handler = functools.partial(InstrumentHandler, directory=str(instrument))
    socketserver.TCPServer.allow_reuse_address = True
    with socketserver.TCPServer(("0.0.0.0", port), handler) as httpd:
        actual = httpd.server_address[1]
        # Flushed explicitly: the listener instruction has to be readable
        # while the server is still running, and buffered stdout would
        # withhold it until the process ends.
        print(f"language: {lang}", flush=True)
        print(f"on this machine:  http://127.0.0.1:{actual}/page.html", flush=True)
        print(f"on the network:   http://{lan_address()}:{actual}/page.html", flush=True)
        print(flush=True)
        print("Give the listener this instruction:", flush=True)
        print(flush=True)
        print(
            "  You will hear the same sentence read twice, by two different systems. For each one,\n"
            "  pick the version that sounds more like a person talking. If they sound the same to\n"
            "  you, press \"Both the same\", that is a useful answer too. There are 20 pairs and it\n"
            "  takes about five minutes. Please use headphones if you can. When you finish, press\n"
            "  \"Download your answers\" and send me that file.",
            flush=True,
        )
        print(flush=True)
        print("Do not tell them which system is which.", flush=True)
        print(f"Put their file in {instrument / 'responses'}/", flush=True)
        print("Ctrl-C to stop.", flush=True)
        try:
            httpd.serve_forever()
        except KeyboardInterrupt:
            print()
    return 0


def collect_responses(root: Path) -> list[Path]:
    files: list[Path] = []
    for lang in LANGS:
        directory = root / lang / "responses"
        if not directory.is_dir():
            continue
        files.extend(sorted(directory.glob("*.json")))
    return files


def score(root: Path) -> int:
    files = collect_responses(root)
    if not files:
        raise SystemExit(
            f"no answer files found under {root}/*/responses/. "
            f"Put the listeners' downloads there and run this again."
        )
    instruments = []
    for lang in LANGS:
        if (root / lang / "page.html").exists():
            instruments += ["--instrument", str(root / lang)]
    argv = [*instruments, "--responses", *[str(f) for f in files], "--gate"]
    return analysis_main(argv)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--lang", choices=LANGS, help="serve this language's instrument")
    ap.add_argument("--score", action="store_true", help="score the sessions that came back")
    ap.add_argument("--root", type=Path, default=DEFAULT_ROOT, help="where the instruments live")
    ap.add_argument("--port", type=int, default=8777, help="port to serve on")
    a = ap.parse_args(argv)

    if a.score:
        return score(a.root)
    if a.lang:
        return serve(a.lang, a.root, a.port)
    ap.error("give --lang to serve an instrument, or --score to score the sessions")


if __name__ == "__main__":
    raise SystemExit(main())
