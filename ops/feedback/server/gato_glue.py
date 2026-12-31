"""Server-side port of the browser glue: same plan() contract, paths under GATO_HOME."""

import os
from types import ModuleType

GATO_HOME = os.environ.get("GATO_HOME", "/gato")
import importlib.util
import json
import re

MAX_CHARS = 500
_modules: dict[str, ModuleType] = {}


def load(code: str) -> None:
    # Every repository calls its module `phonemes`, so each gets a private name.
    spec = importlib.util.spec_from_file_location(
        f"phonemes_{code}", f"{GATO_HOME}/{code}/g2p/phonemes.py"
    )
    if spec is None or spec.loader is None:
        raise ImportError(f"could not load g2p for {code}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    _modules[code] = module
    module.LANGS[code]("a")  # imports the converter now


def plan(code: str, name: str, vocab: str, text: str) -> str:
    """JSON: either {error} or {ipa, warning, parts}, where parts are lists of token ids."""
    phonemes = _modules[code]
    ipa = phonemes.LANGS[code]
    text = " ".join(text.split())  # a bare newline would glue two words together
    if not text:
        return _error("Type a sentence first.")
    if len(text) > MAX_CHARS:
        return _error(f"The text has {len(text)} characters. The limit is {MAX_CHARS}.")
    spoken = ipa(text)
    has_digits = bool(re.search(r"\d", text))
    if not any(c.isalpha() and c not in "ˈˌːʰʲ" for c in spoken):
        if has_digits:
            return _error(
                "Digits are skipped, so there is nothing left to say. Write numbers as words."
            )
        return _error(
            f"There is nothing to pronounce in this text. Write words in {name}."
        )
    parts = (
        [text]
        if len(spoken) < 350
        else [p for p in re.split(r"(?<=[.!?…])\s+", text) if p.strip()]
    )
    if any(len(ipa(p)) > 500 for p in parts):
        return _error("A sentence is too long. Split it with full stops.")
    vocab = json.loads(vocab)
    return json.dumps(
        {
            "ipa": spoken,
            "warning": "Digits are skipped. Write numbers as words."
            if has_digits
            else None,
            "parts": [phonemes.tokens(ipa(p), vocab) for p in parts],
        }
    )


def _error(message: str) -> str:
    return json.dumps({"error": message})
