"""Lets the speaker hear the symbols on the benchmark page: python bench/listen.py     (needs espeak-ng, wasmtime and dist/)

Runs on this computer only, at 127.0.0.1:8737, for as long as the speaker works. The page sends the symbols it shows, with the
speaker's corrections, and gets sound back. espeak-ng never sees the written sentence, so it cannot say anything else than the
symbols. Inside Spanish and Catalan words it softens b, d and g between vowels, as speakers do.

/read is the other way round: our pack turns words that the speaker typed in normal spelling into symbols.
"""
import re, subprocess, sys, threading, unicodedata
from functools import cache
from pathlib import Path
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlsplit

PORT = 8737
ROOT = Path(__file__).resolve().parent.parent
BUSY = threading.Lock()
# Catalan and Italian use the Spanish voice: their own voices change unstressed vowels, which would hide mistakes.
VOICES = dict(ca="es", de="de", en="en-us", es="es", fr="fr-fr", it="es", pt="pt-br")
CODES = {**{c: c for c in "aeioubdfhjklmnpstvwxyz"}, "r": "R", "ɾ": "*", "ɡ": "g", "ɲ": "n^", "ʃ": "S", "ʒ": "Z", "ʎ": "l^", "ʝ": "J^", "ʧ": "tS",
         "ʤ": "dZ", "ʦ": "ts", "ʣ": "dz", "θ": "T", "ð": "D", "ŋ": "N", "ɛ": "E", "ɔ": "O", "ə": "@", "ɪ": "I", "ʊ": "U", "ʌ": "V", "æ": "a",
         "ø": "Y", "œ": "W", "ɑ": "a", "ˈ": "'", "ˌ": ",", "ː": ":"}
OWN = dict(
    de={"ʁ": "r", "ɐ": "3", "ç": "C", "ʏ": "y", "ɑ̃": "A~"},
    en={"ɑ": "A:", "ɜ": "3:", "ɹ": "r", "ɔ": "O:"},
    fr={"ʁ": "r", "ɥ": "y", "ɑ̃": "A~", "ɛ̃": "E~", "ɔ̃": "O~", "œ̃": "W~"},
    pt={"ɐ": "&/", "ʁ": "x", "ɐ̃": "&~"},
)


def word(lang, ipa):
    """One word in the codes of espeak-ng. Signs that it has no code for are left out."""
    codes, out = {**CODES, **OWN.get(lang, {})}, []
    for s in re.findall(".\u0303?", unicodedata.normalize("NFD", ipa).replace("c\u0327", "ç")):
        if s in codes:
            out.append(codes[s])
        elif s[0] in codes:
            out.append(codes[s[0]] + "~" * (s[0] in "aeiouy"))
    if lang == "fr" and "'" not in out:  # the pack writes no stress: it is always on the last full vowel
        vowels = [i for i, c in enumerate(out) if c[0] in "aeiouyYWAEO&"] or [i for i, c in enumerate(out) if c == "@"]
        if len(vowels) > 1:
            out[vowels[-1]] = "'" + out[vowels[-1]]
    if VOICES[lang] == "es":  # this voice says a soft d in "por dos", close to an l; "_" keeps it hard. Italian has no soft ones.
        out = ["_" + c if c in ("b", "d", "g") and (lang == "it" or not any(x not in "',"for x in out[:i])) else c for i, c in enumerate(out)]
    line = "|".join(out).replace("'|", "'").replace(",|", ",").replace("|:", ":")
    if lang == "en":
        line = re.sub(r"([ae])\|([IU])", r"\1\2", line).replace("o|U", "oU").replace("O:|I", "OI")
    if lang == "de":
        line = line.replace("a|I", "aI").replace("a|U", "aU").replace("O|y", "OY")
    return line


def line(lang, ipa):
    """A whole reading; a comma or full stop becomes a pause."""
    out = []
    for w in ipa.split():
        if code := word(lang, w):
            out.append(code)
        if unicodedata.category(w[-1]).startswith("P") and out:
            out.append("_:")
    return f"[[{' '.join(out)}]]"


def sound(lang, ipa, speed):
    return subprocess.run(["espeak-ng", "-v", VOICES[lang], "-s", str(speed), "--stdout", line(lang, ipa)], capture_output=True, check=True, timeout=20).stdout


@cache
def pack(lang):
    sys.path.insert(0, str(ROOT / "py"))
    from tiny_g2p import G2P
    return G2P(ROOT / "dist/g2p.wasm", ROOT / f"dist/{lang}.pack")


def read(lang, text):
    with BUSY:
        return pack(lang).ipa(text)


class Player(BaseHTTPRequestHandler):
    def do_GET(self):
        url = urlsplit(self.path)
        ask = {k: v[0] for k, v in parse_qs(url.query).items()}
        lang, ipa, speed = ask.get("lang"), ask.get("ipa", ""), ask.get("speed", "130")
        if url.path == "/read" and lang in VOICES and 0 < len(ask.get("text", "")) <= 200:
            return self.answer("text/plain; charset=utf-8", read(lang, ask["text"]).encode())
        if url.path != "/say" or lang not in VOICES or not 0 < len(ipa) <= 600 or not re.fullmatch("[0-9]{2,3}", speed):
            return self.send_error(400)
        self.answer("audio/wav", sound(lang, ipa, min(max(int(speed), 80), 200)))

    def answer(self, kind, body):
        self.send_response(200)
        # The page is a file, so for the browser it is another site.
        for k, v in {"Content-Type": kind, "Content-Length": len(body), "Cache-Control": "no-store", "Access-Control-Allow-Origin": "*"}.items():
            self.send_header(k, str(v))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *a):
        pass


if __name__ == "__main__":
    print(f"The play buttons of the benchmark pages work while this runs (port {PORT}). Stop with Ctrl-C.", flush=True)
    ThreadingHTTPServer(("127.0.0.1", PORT), Player).serve_forever()
