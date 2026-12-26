"""Text to Kitten Pico token ids, per language, with our own converters."""
import importlib.util
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
_cache = {}


def _load(name):
    if name not in _cache:
        beside = HERE / f"{name}.py"  # in a released package the converters lie next to this file
        spec = importlib.util.spec_from_file_location(name, beside if beside.exists() else HERE.parents[1] / "training" / f"{name}.py")
        _cache[name] = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(_cache[name])
    return _cache[name]


def _soften(s, g_after_n):
    """Kitten writes soft b d g as β ð ɣ, except after a nasal (d also after l)."""
    def after(no):
        return r"(?:(?<=[^\W" + no + r"])|(?<=[^\W" + no + r"] ))(ˈ?)"
    s = re.sub(after("mn") + "b", r"\1β", s)
    s = re.sub(after("mnl") + r"d(?!\b)", r"\1ð", s)
    return re.sub(after(g_after_n) + "ɡ", r"\1ɣ", s)


def _diphthongs(s):
    for a, b in (("aj", "I"), ("aw", "W"), ("ej(?![aeiouəɛɔˈ])", "A")):
        s = re.sub(a, b, s)
    return s


def spanish(text):
    s = _soften(_diphthongs(re.sub("[¿¡]", "", _load("ipa").spanish_to_ipa(text))), "mn")
    s = re.sub(r"n(?=ɡ)", "ŋ", s)
    return re.sub(r"e(?=[nŋ][^\Waeiouˈjw])", "ɛ", s)


def catalan(text):
    return _soften(_diphthongs(re.sub("[¿¡]", "", _load("ipa_ca").catalan_to_ipa(text))), "mnŋ")


def galician(text):
    return _soften(_diphthongs(re.sub("[¿¡]", "", _load("ipa_gl").galician_to_ipa(text))), "mnŋ")


def basque(text):
    return _soften(_diphthongs(re.sub("[¿¡]", "", _load("ipa_eu").basque_to_ipa(text))), "mnŋ")


def polish(text):
    return _load("ipa_pl").polish_to_ipa(text)


def dutch(text):
    return _load("ipa_nl").dutch_to_ipa(text)


def indonesian(text):
    return _diphthongs(_load("ipa_id").indonesian_to_ipa(text))


def greek(text):
    return _load("ipa_el").greek_to_ipa(text)


LANGS = {"es": spanish, "ca": catalan, "gl": galician, "eu": basque, "pl": polish, "nl": dutch, "id": indonesian,
         "el": greek}
# Sounds the Spanish weights never learned, and the Spanish sound each one starts from.
START_FROM = {"ca": {"ə": "a", "ɔ": "o", "z": "s", "ʣ": "ʦ", "ʤ": "ʧ", "ʒ": "ʝ", "ʃ": "ʧ"},
              "gl": {"ɔ": "o", "ʃ": "ʧ"},
              "eu": {"ʂ": "s", "ʃ": "ʧ", "ʦ": "ʧ", "ꭧ": "ʧ", "c": "ʧ", "ɟ": "ʝ"},
              "pl": {"ɔ": "o", "ɨ": "i", "v": "b", "z": "s", "ʂ": "s", "ʒ": "ʝ", "ɕ": "s", "ʑ": "s", "ʦ": "ʧ", "ʣ": "ʧ",
                     "ꭧ": "ʧ", "ʤ": "ʧ", "ʨ": "ʧ", "ʥ": "ʧ", "̃": "ŋ"},
              "nl": {"ɑ": "a", "ə": "a", "ɪ": "i", "ɔ": "o", "ʏ": "u", "y": "i", "ø": "e", "œ": "e", "h": "x", "v": "f", "z": "s",
                     "ʋ": "w", "ʃ": "ʧ", "ʒ": "ʝ", "ʤ": "ʧ"},
              "id": {"ə": "a", "ʔ": "k", "h": "x", "z": "s", "ʃ": "ʧ", "ʤ": "ʧ"},
              "el": {"v": "β", "z": "s", "c": "k", "ɟ": "ɡ", "ç": "x", "ʦ": "ʧ", "ʣ": "ʧ"}}

# The same for the other released weights. All of them were trained on from the English ones, so a
# symbol whose embedding still equals the English one was never used in that language.
START_FROM_BASE = {("pl", "ru"): {"ʂ": "ʃ", "ɨ": "y", "ɲ": "n", "ʨ": "ʧ", "ʥ": "ʤ", "ꭧ": "ʧ", "ʣ": "z", "̃": "ŋ"},
                   ("nl", "de"): {"ʋ": "v", "ɣ": "x", "ɑ": "a"}}


def start_from(lang, base="es"):
    """{new symbol: known symbol} for LANG trained on from the released BASE weights."""
    return START_FROM.get(lang, {}) if base == "es" else START_FROM_BASE[lang, base]


def tokens(ipa, vocab):
    """Kitten's frame: silence, phonemes, an ellipsis, silence."""
    return [0] + [vocab[c] for c in ipa if c in vocab] + [10, 0]


def unknown(ipa, vocab):
    return sorted({c for c in ipa if c not in vocab})
