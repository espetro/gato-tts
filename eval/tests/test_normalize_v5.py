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


def test_v5_is_default():
    # flipped 2026-12-22 after independent review (docs/research/2026-12-22-v5-independent-review.md)
    assert NORMALIZATION_VERSION == "v5"


def test_english_is_v4_unchanged():
    for row in load_rows(DEFAULT_DB):
        if row["kind"] == "utterance" and row["lang"] == "en":
            # A synthesis/error row records a failed synthesis, so it has a
            # reference and an error but no hypothesis. Only the rows that
            # carry a hypothesis have text to normalize.
            if "hypothesis" not in row.get("extra", {}):
                continue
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
    # written remainder after a spoken or written scale word; without the word it stays an error
    ("de 2 millions 403 118 à", "de 2403118 à"),
    ("de 2 403118 à", "de 2 403118 à"),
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


# slice 5: a digit reference and its spoken form must normalize identically
MARKER_PAIRS = [
    ("es", "La reunión es el 3 de marzo de 2027 a las 9:45 de la mañana.",
     "La reunión es el tres de marzo de dos mil veintisiete a las nueve y cuarenta y cinco de la mañana."),
    ("es", "La factura es de 1.099,99 euros", "La factura es de mil noventa y nueve euros con noventa y nueve céntimos"),
    ("es", "La factura es de 1.099,99 euros", "La factura es de 1099 euros con 99 céntimos"),
    ("es", "Llegó en 1.er lugar, ella en 2.º, y empataron en el 3.er puesto.",
     "Llegó en primer lugar, ella en segundo, y empataron en el tercer puesto."),
    ("es", "el 21.º", "el vigésimo primero"),
    ("de", "Die Besprechung ist am 3. März 2027 um 9:45 Uhr.",
     "Die Besprechung ist am dritten März zweitausendsiebenundzwanzig um neun Uhr fünfundvierzig."),
    ("de", "Die Rechnung beträgt 1.099,99 Euro", "Die Rechnung beträgt eintausendneunundneunzig Euro neunundneunzig"),
    ("de", "am 25. Dezember", "am fünfundzwanzigsten Dezember"),
    ("fr", "La réunion aura lieu le 3 mars 2027 à 9 h 45.",
     "La réunion aura lieu le trois mars deux mille vingt-sept à neuf heures quarante-cinq."),
    ("fr", "La facture s'élève à 1 099,99 euros", "La facture s'élève à mille quatre-vingt-dix-neuf euros quatre-vingt-dix-neuf"),
    ("fr", "La facture s'élève à 1 099,99 euros",
     "La facture s'élève à mille quatre-vingt-dix-neuf euros et quatre-vingt-dix-neuf centimes"),
    ("fr", "Il a fini 1er, elle est arrivée 2e, et la 3e place, la 21e.",
     "Il a fini premier, elle est arrivée deuxième, et la troisième place, la vingt et unième."),
    ("fr", "la 22e", "la vingt-deuxième"),
]


@pytest.mark.parametrize("lang,reference,spoken", MARKER_PAIRS)
def test_marker_pairs(lang, reference, spoken):
    assert n5(spoken, lang) == n5(reference, lang)


MARKER_NEGATIVES = [
    ("es", "un segundo", "un segundo"),
    ("es", "cinco segundo", "5 segundo"),
    ("es", "2 euros con 5 personas", "2 euros con 5 personas"),
    ("es", "cinco euros cinco céntimos", "5.05 euros"),
    ("es", "2 euros, 50 personas", "2 euros 50 personas"),
    ("fr", "une seconde", "une seconde"),
    ("de", "um 9 Uhr, 45 Personen", "um 9 uhr 45 personen"),
]


@pytest.mark.parametrize("lang,text,expected", MARKER_NEGATIVES)
def test_marker_negatives(lang, text, expected):
    assert n5(text, lang) == expected


PHONE_PINS = [
    # 174554Z-kitten es-phones-001, qwen: the whole number read in groups
    (
        "es",
        "Llama al más treinta y cuatro novecientos quince cincuenta y cinco cero uno treinta y dos o a la extensión cuatro mil cuatrocientos siete en horario de oficina.",
        "llama al más 34915550132 o a la extensión 4407 en horario de oficina",
    ),
    ("fr", "Appelez le plus 33 un 55 55 01 32 ou le poste 4 407", "appelez le plus 33155550132 ou le poste 4407"),
    (
        "de",
        "plus neunundvierzig dreißigtausendfünfhundertfünfundfünfzig null eins drei zwei oder durchwahl viertausendvierhundertsieben",
        "plus 49305550132 oder durchwahl 4407",
    ),
    # 173319Z-piper de-phones-001: "30.555" spoken as one number is the same digit string
    ("de", "plus neun und vierzig dreißigtausend fünfhundertfünf und fünfzig Null eins drei zwei", "plus 49305550132"),
    # "dreitausend" for "30.555" loses a digit and stays wrong
    ("de", "plus neunundvierzig dreitausendfünfhundertfünfundfünfzig null eins drei zwei", "plus 4935550132"),
    # no cue, no join
    ("es", "2 403 118", "2 403 118"),
    ("es", "cinco cinco uno", "5 5 uno"),
    ("de", "vier vier null sieben", "4 4 0 7"),
    ("es", "más una vez", "más una vez"),
]


@pytest.mark.parametrize("lang,text,expected", PHONE_PINS)
def test_phone_runs(lang, text, expected):
    assert n5(text, lang) == expected


@pytest.mark.parametrize(
    "lang,reference",
    [
        ("es", "Llama al +34 915 55 01 32"),
        ("fr", "Appelez le +33 1 55 55 01 32"),
        ("de", "Rufen Sie +49 30 555 0132"),
    ],
)
def test_phone_reference_unchanged_from_v4(lang, reference):
    assert n5(reference, lang) == normalize(reference, lang, version="v4")


def _nospace(text: str) -> str:
    return text.replace(" ", "")


def test_roundtrip_ko():
    # anchored by 원; 1 is not special in Korean
    failures = [
        (n, words, got)
        for n, words in _fixture("ko")
        if _nospace(got := n5(f"{words} 원", "ko")) != f"{n}원"
    ]
    assert failures[:10] == []


# ko is scored as CER with spaces stripped, so pins compare that way
KO_PINS = [
    ("천구백구십구 년 십이 월 이십오 일에", "1999년12월25일에"),
    ("천이백사십칠 개이고 단가는 삼십팔점오입니다", "1247개이고단가는38.5입니다"),
    ("삼십팔 점 오", "38.5"),
    ("아홉 시가 되자 열일곱 명의 증인이", "9시가되자17명의증인이"),
    ("거의 사십 년에 걸친", "거의40년에걸친"),
    ("천구백구십 원", "1990원"),
    ("백구만 구천구백구십 원", "1099990원"),
    ("이백일 원", "201원"),
    ("십칠 시", "17시"),
    ("200만 원", "2000000원"),
    ("240만 3118명", "2403118명"),
    ("유월에", "6월에"),
    ("공이 오오오 공일삼이", "025550132"),
    ("내선 사사공칠번으로", "내선4407번으로"),
    # 185516Z-melotts numbers: the defects stay
    ("1, 200만 흔 일곱 개", "12000000흔7개"),
    ("이 사영삼 백십팔 명에서", "이사영삼118명에서"),
]


@pytest.mark.parametrize("text,expected", KO_PINS)
def test_ko_pins(text, expected):
    assert _nospace(n5(text, "ko")) == expected


KO_UNCHANGED = [
    "청구 금액은", "천구 금액은", "회사", "오전", "이 software는", "이번 주말", "사회 문제", "만일",
    "영원히", "김 박사는", "구 시", "사 시쯤", "두 사람은", "아니, 아니", "공이 오",
    "아마도", "일반", "오늘",
]


@pytest.mark.parametrize("text", KO_UNCHANGED)
def test_ko_homographs_and_wrong_readings_stay(text):
    assert n5(text, "ko") == normalize(text, "ko", version="v4")
