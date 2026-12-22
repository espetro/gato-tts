"""Normalization v5: es/fr/de/ko spoken-number fold. Exact strings, not properties."""

from __future__ import annotations

import gzip
import json
from pathlib import Path

import pytest

from ttseval.report import DEFAULT_DB, load_rows
from ttseval.score import NORMALIZATION_VERSION, error_rate, normalize


FIXTURES = Path(__file__).parent / "fixtures"


def n5(text: str, lang: str) -> str:
    return normalize(text, lang, version="v5")


def test_v5_is_opt_in():
    assert NORMALIZATION_VERSION == "v4"


def test_english_is_v4_unchanged():
    for row in load_rows(DEFAULT_DB):
        if row["kind"] == "utterance" and row["lang"] == "en":
            for key in ("reference", "hypothesis"):
                text = row["extra"][key]
                assert n5(text, "en") == normalize(text, "en", version="v4")


def _fixture(lang: str) -> list:
    with gzip.open(FIXTURES / f"numbers-{lang}.json.gz", "rt", encoding="utf-8") as f:
        return json.load(f)


def _roundtrip_failures(lang: str) -> list:
    # "uno"/"un"/"ein" alone never folds, so 1 is excluded here and pinned separately
    return [
        (n, words, got)
        for n, words in _fixture(lang)
        if n != 1 and (got := n5(words, lang)) != str(n)
    ]


def test_roundtrip_es():
    assert _roundtrip_failures("es")[:10] == []


# Exact pins. Left: text as written by a reference or an ASR lane; right: v5 output.
ES_PINS = [
    # 174554Z-kitten-nano es-numbers-002, qwen: digits mixed with scale words
    ("de 2 millones 403 mil 118 a 2 millones 511 mil 6", "de 2403118 a 2511006"),
    # 173200Z-piper es-numbers-002, qwen
    (
        "de dos millones cuatrocientos tres mil ciento dieciocho a dos millones quinientos once mil seis",
        "de 2403118 a 2511006",
    ),
    ("de 2.403.118 a 2.511.006", "de 2403118 a 2511006"),
    ("mil doscientas cuarenta y siete unidades a treinta y ocho coma cinco euros", "1247 unidades a 38.5 euros"),
    ("mil noventa y nueve coma noventa y nueve euros", "1099.99 euros"),
    # never repair: the dropped "millones" stays visible
    ("dos mil cuatrocientos tres mil ciento dieciocho", "2403 mil 118"),
    ("2 403 118", "2 403 118"),
    # 192954Z-qwen3-tts-0.6b dates-001: wrong year stays wrong
    ("dos mil veintiuna", "2021"),
    # two numbers side by side
    ("A las nueve, diecisiete testigos", "a las 9 17 testigos"),
    ("nueve diecisiete", "9 17"),
    ("veinte. Uno", "20 uno"),
    # articles never fold alone
    ("cada una en una década", "cada una en una década"),
    ("un millón", "1000000"),
    ("cero uno", "0 1"),
    ("uno coma cinco", "1.5"),
    # 173200Z-piper ordinals: suffix read aloud stays wrong
    ("uno punto el lugar", "uno punto el lugar"),
    ("por ciento", "por ciento"),
    # English words are not folded
    ("más Twenty cuatro", "más twenty 4"),
]


@pytest.mark.parametrize("text,expected", ES_PINS)
def test_es_pins(text, expected):
    assert n5(text, "es") == expected


def test_roundtrip_de():
    assert _roundtrip_failures("de")[:10] == []


DE_PINS = [
    ("eintausendzweihundertsiebenundvierzig Artikel zu je achtunddreißig Komma fünf Euro", "1247 artikel zu je 38.5 euro"),
    ("1.247 Artikel zu je 38,5 Euro", "1247 artikel zu je 38.5 euro"),
    (
        "von zwei Millionen vierhundertdreitausendeinhundertachtzehn auf zwei Millionen fünfhundertelftausendsechs",
        "von 2403118 auf 2511006",
    ),
    ("neunzehnhundertneunundneunzig", "1999"),
    # 173319Z-piper phones-001: units and tens split by the ASR; the wrong digits stay wrong
    ("neun und vierzig", "49"),
    ("drei und vier", "3 und 4"),
    # whole-token requirement
    ("Jahrzehnt dreifach", "jahrzehnt dreifach"),
    # 174719Z-kitten-nano: not German, stays as words
    ("einundzweihundertsiebenundvierzig", "einundzweihundertsiebenundvierzig"),
    ("zweitausendvierhundertdreitausendeinhundert", "zweitausendvierhundertdreitausendeinhundert"),
    ("ein Artikel und eine Million", "ein artikel und 1000000"),
    ("hundert ein Mann", "100 ein mann"),
    # 192954Z-qwen3-tts-0.6b: separator read aloud folds to a decimal and stays wrong
    ("ein Punkt zweihundertsiebenundvierzig", "1.247"),
    # 174719Z-kitten-nano: dropped group stays wrong
    ("neunundneunzig Komma neunneun", "99.99"),
]


@pytest.mark.parametrize("text,expected", DE_PINS)
def test_de_pins(text, expected):
    assert n5(text, "de") == expected


def test_roundtrip_fr():
    assert _roundtrip_failures("fr")[:10] == []


def test_fr_70_to_99_exhaustive():
    spoken = dict(_fixture("fr"))
    assert [n for n in range(70, 100) if n5(spoken[n], "fr") != str(n)] == []


FR_PINS = [
    # 173238Z-piper fr-numbers-001, qwen
    ("mille deux cent quarante-sept articles à trente-huit virgule cinq euros", "1247 articles à 38.5 euros"),
    ("1 247 articles à 38,5 euros", "1247 articles à 38.5 euros"),
    ("vers dix sept h", "vers 17 h"),
    ("septante et un, nonante neuf", "71 99"),
    # 173238Z-piper dates-001: 2025 for 2027 stays wrong
    ("deux mille vingt et cinq", "2020 et 5"),
    # never re-joined by the space-thousands rule
    ("deux quatre cent trois", "2 403"),
    # 173238Z-piper numbers-002: piper really said 611,006
    ("six cent onze mille six", "611006"),
    ("2e, et ils", "2° et ils"),
    ("vingt et un", "21"),
    ("un article, une place", "un article une place"),
    # 192954Z-qwen3-tts-0.6b currency-001: a bare scale stays literal
    ("en millions de yuans", "en millions de yuans"),
    ("cent pour cent", "100 pour cent"),
]


@pytest.mark.parametrize("text,expected", FR_PINS)
def test_fr_pins(text, expected):
    assert n5(text, "fr") == expected
