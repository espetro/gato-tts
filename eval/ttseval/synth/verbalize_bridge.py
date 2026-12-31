"""Node bridge to the committed TypeScript verbalizer.

The verbalizer that ships in the runtime (runtime/web/src/verbalize) is the
single source of truth for number reading; this bridge calls it through a
persistent node subprocess (node runs the TS natively) so the eval harness
verbalizes exactly what the product would. It never falls back to passing
text through unverbalized: a missing node, a missing module, or a runner
error raises here and the utterance scores as a synthesis failure.
"""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
RUNNER = Path(__file__).resolve().with_name("verbalize_runner.mjs")
KNOWN_LANGS = ("ca", "en", "es", "fr", "de", "gl", "ko", "pl")


class VerbalizeError(RuntimeError):
    pass


class Verbalizer:
    """One node subprocess per instance; lazily started, reused across calls."""

    def __init__(self, node: str | None = None):
        self.node = node or shutil.which("node")
        if self.node is None:
            raise VerbalizeError(
                "node is required for verbalized synthesis (verb: specs) but "
                "was not found on PATH; install node or use a raw spec"
            )
        if not (REPO_ROOT / "runtime/web/src/verbalize/index.ts").exists():
            raise VerbalizeError(
                f"verbalizer module missing at {REPO_ROOT}/runtime/web/src/verbalize/"
            )
        if not RUNNER.exists():
            raise VerbalizeError(f"verbalize runner missing at {RUNNER}")
        self._proc: subprocess.Popen | None = None
        self._cache: dict[tuple[str, str], str] = {}

    def _ensure_proc(self) -> subprocess.Popen:
        if self._proc is not None and self._proc.poll() is None:
            return self._proc
        self._proc = subprocess.Popen(
            [self.node, str(RUNNER)],
            cwd=str(REPO_ROOT),
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
        )
        return self._proc

    def verbalize(self, text: str, lang: str) -> str:
        key = (text, lang)
        if key in self._cache:
            return self._cache[key]
        if lang not in KNOWN_LANGS:
            raise VerbalizeError(
                f"verbalizer does not serve lang {lang!r}; known: {', '.join(KNOWN_LANGS)}"
            )
        proc = self._ensure_proc()
        try:
            proc.stdin.write(json.dumps({"text": text, "lang": lang}, ensure_ascii=False) + "\n")
            proc.stdin.flush()
            line = proc.stdout.readline()
        except (BrokenPipeError, OSError) as exc:
            raise VerbalizeError(
                f"verbalize runner died mid-run (rc={proc.poll()}): {exc}; "
                f"stderr: {proc.stderr.read()[:500]}"
            ) from exc
        if not line:
            raise VerbalizeError(
                f"verbalize runner produced no output (rc={proc.poll()}): "
                f"{proc.stderr.read()[:500]}"
            )
        reply = json.loads(line)
        if "error" in reply:
            raise VerbalizeError(f"verbalize runner: {reply['error']}")
        out = reply["verbalized"]
        self._cache[key] = out
        return out

    def close(self) -> None:
        if self._proc is not None and self._proc.poll() is None:
            self._proc.terminate()
            try:
                self._proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self._proc.kill()
        self._proc = None

    def __del__(self):  # best-effort cleanup; explicit close() preferred
        try:
            self.close()
        except Exception:
            pass


_SHARED: Verbalizer | None = None


def verbalize_text(text: str, lang: str) -> str:
    """Verbalize through the shared bridge process (one node per harness run)."""
    global _SHARED
    if _SHARED is None:
        _SHARED = Verbalizer()
    return _SHARED.verbalize(text, lang)
