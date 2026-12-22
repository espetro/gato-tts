"""Exact-string pins for es/fr/de normalizers v1 (epoch v4 dispatch).

Every case comes from a format in eval/ttseval/suites/hardtext-{es,fr,de}.jsonl
or from a variant seen in stored whisper-small hypotheses for those suites.
"""

import pytest

from ttseval.score import normalize

CASES = {
    "es": [
        # numbers: dot thousands, decimal comma
        ("El total es 1.247 unidades a 38,5 euros cada una.", "el total es 1247 unidades a 38.5 euros cada una"),
        ("1247 unidades a 38,50 euros", "1247 unidades a 38.5 euros"),
        ("2.403.118 a 2.511.006", "2403118 a 2511006"),
        ("2,403,118", "2403118"),
        ("1.099,99 euros", "1099.99 euros"),
        ("1099,99 euros", "1099.99 euros"),
        # a misread digit stays an error (hypothesis 12.247 vs reference 1.247)
        ("12.247", "12247"),
        # currency
        ("38,5 €", "38.5 euros"),
        ("€5", "5 euros"),
        ("1 euro", "1 euros"),
        ("en dólares o en yenes", "en dólares o en yenes"),
        ("$20", "20 dólares"),
        # clock times
        ("a las 9:45 de la mañana", "a las 9 45 de la mañana"),
        ("a las 9.45 de la mañana", "a las 9 45 de la mañana"),
        # ordinals
        ("1.er lugar, 2.º, y el 3.er puesto", "1° lugar 2° y el 3° puesto"),
        ("2.ª", "2°"),
        ("primer lugar", "1° lugar"),
        # phone
        ("+34 915 55 01 32", "más 34915550132"),
        ("más 34915-550-132", "más 34915550132"),
        # abbreviations
        ("El Dr. García llegó a la Av. de la Constitución", "el doctor garcía llegó a la avenida de la constitución"),
        ("a las 5 p. m.", "a las 5 pm"),
        ("a las 5 p.m.", "a las 5 pm"),
        ("etc.", "etcétera"),
        # emails are not protected: the local part is just words (known limit, symmetric on both sides)
        ("dra.martinez-lopez@instituto.es", "doctora martinez lopez instituto es"),
        # punctuation
        ("Espera... ¿hablas en serio? ¡No!", "espera hablas en serio no"),
    ],
    "fr": [
        ("1 247 articles à 38,5 euros", "1247 articles à 38.5 euros"),
        ("1\u00a0247 articles", "1247 articles"),
        ("1\u202f247 articles", "1247 articles"),
        ("2 403 118 à 2 511 006", "2403118 à 2511006"),
        ("2,403,118", "2403118"),
        ("1 099,99 euros", "1099.99 euros"),
        ("1099,99 €", "1099.99 euros"),
        ("en dollars ou en yens", "en dollars ou en yens"),
        ("un yen", "un yens"),
        ("3 mars 2027 à 9 h 45", "3 mars 2027 à 9 h 45"),
        ("à 9h45", "à 9 h 45"),
        ("à 9:45", "à 9 h 45"),
        ("à 9 heures 45", "à 9 h 45"),
        ("vers 17 h.", "vers 17 h"),
        ("17 heures", "17 h"),
        ("pendant les heures de bureau", "pendant les heures de bureau"),
        ("1er, 2e, 3e", "1° 2° 3°"),
        ("2ème", "2°"),
        ("deuxième", "2°"),
        ("+33 1 55 55 01 32", "plus 33155550132"),
        ("Le Dr Martin a rejoint le Pr Lee sur l'av. de la République", "le docteur martin a rejoint le professeur lee sur l avenue de la république"),
        ("l'avenue", "l avenue"),
        ("Attends... tu es sérieux ? « peut-être »", "attends tu es sérieux peut être"),
        ("c\u2019est", "c est"),
    ],
    "de": [
        ("1.247 Artikel zu je 38,5 Euro", "1247 artikel zu je 38.5 euro"),
        ("2.403.118 auf 2.511.006", "2403118 auf 2511006"),
        ("1.099,99 Euro", "1099.99 euro"),
        ("1099,99 Euro", "1099.99 euro"),
        ("38,5 €", "38.5 euro"),
        ("38,5 Euros", "38.5 euro"),
        ("in Dollar oder Yen", "in dollar oder yen"),
        ("5 $", "5 dollar"),
        ("3. März 2027 um 9:45 Uhr", "3° märz 2027 um 9 45 uhr"),
        ("dritten März 2027", "3° märz 2027"),
        ("um 9.45 Uhr", "um 9 45 uhr"),
        ("Erster, Zweite, dritten Platz", "1° 2° 3° platz"),
        ("1. Platz", "1° platz"),
        # a bare number with a period is not an ordinal unless a month or ordinal noun follows
        ("Es kostet 5. Dann geht es", "es kostet 5 dann geht es"),
        ("+49 30 555 0132", "plus 49305550132"),
        ("Dr. Schmidt traf Prof. Lee in der Hauptstr. gegen ca. 17 Uhr.", "doktor schmidt traf professor lee in der hauptstrasse gegen circa 17 uhr"),
        ("Hauptstraße", "hauptstrasse"),
        ("z. B. das", "zum beispiel das"),
        ("„vielleicht“", "vielleicht"),
        ("Wärme", "wärme"),
    ],
}


@pytest.mark.parametrize(
    "lang,raw,expected",
    [(lang, raw, exp) for lang, rows in CASES.items() for raw, exp in rows],
)
def test_exact(lang, raw, expected):
    assert normalize(raw, lang, "v4") == expected


@pytest.mark.parametrize("lang", ["es", "fr", "de"])
def test_reference_and_variant_meet(lang):
    pairs = {
        "es": ("38,5 euros a las 9:45", "38,5 € a las 9.45"),
        "fr": ("2 403 118 à 9 h 45", "2,403,118 à 9h45"),
        "de": ("1.099,99 Euro um 9:45 Uhr", "1099,99 € um 9.45 Uhr"),
    }
    a, b = pairs[lang]
    assert normalize(a, lang, "v4") == normalize(b, lang, "v4")


def test_misread_grouping_still_differs():
    assert normalize("1.247", "es", "v4") != normalize("12.247", "es", "v4")


def test_suite_texts_all_nonempty():
    import json
    from pathlib import Path

    root = Path(__file__).resolve().parents[1] / "ttseval" / "suites"
    for lang in ("es", "fr", "de"):
        for line in (root / f"hardtext-{lang}.jsonl").read_text().splitlines():
            assert normalize(json.loads(line)["text"], lang, "v4").strip()


def test_v1_unchanged_for_non_english():
    assert normalize("38,5 € à 9h45", "fr", "v1") == "38 5 à 9h45"


def test_english_and_other_langs_untouched_by_dispatch():
    assert normalize("Dr. Smith paid $5.", "en", "v4") == normalize("Dr. Smith paid $5.", "en")
    assert normalize("¿Qué tal?", "pt", "v4") == "qué tal"
