"""Pronunciations are standard Spanish phonology, written by hand, not copied from the code."""

import pytest

from training.ipa import SEED_SPELLING, SYMBOLS, encode_spanish, spanish_to_ipa, word_to_ipa


@pytest.mark.parametrize("word,ipa", [
    ("casa", "kˈasa"), ("canción", "kanθjˈon"), ("ciudad", "θjudˈad"), ("cuidar", "kwidˈaɾ"),
    ("perro", "pˈero"), ("pero", "peɾo"), ("rojo", "rˈoxo"), ("honra", "ˈonra"),
    ("queso", "kˈeso"), ("guitarra", "ɡitˈara"), ("pingüino", "pinɡwˈino"), ("agua", "ˈaɡwa"),
    ("gente", "xˈente"), ("gato", "ɡˈato"), ("llave", "ʎˈabe"), ("yo", "ʝˈo"),
    ("muy", "mˈuj"), ("estoy", "estˈoj"), ("ley", "lˈej"), ("y", "i"), ("día", "dˈia"),
    ("país", "paˈis"), ("baúl", "baˈul"), ("niño", "nˈiɲo"), ("mucho", "mˈuʧo"),
    ("huevo", "wˈebo"), ("hacer", "aθˈeɾ"), ("examen", "eksˈamen"), ("México", "mˈexiko"),
    ("zapato", "θapˈato"), ("bueno", "bwˈeno"), ("reloj", "relˈox"), ("de", "de"),
    ("leer", "leˈeɾ"), ("rápidamente", "rˈapidamˈente"), ("solamente", "sˈolamˈente"),
    ("rock", "rˈok"), ("acción", "akθjˈon"), ("innovar", "innobˈaɾ"), ("veintiséis", "bejntisˈejs"),
])
def test_word(word, ipa):
    assert word_to_ipa(word) == ipa


def test_sentence_keeps_punctuation_and_digits_and_drops_censor_marks():
    assert spanish_to_ipa("¿Qué hora es? [ __ ] Son las 10.") == "¿kˈe ˈoɾa ˈes? sˈon las 10."


def test_every_output_symbol_has_an_id():
    text = "Ça va, São Paulo © 100 % km/h www.x.es Ñandú; ¡olé!\xa0…"
    assert all(0 <= i < len(SYMBOLS) for i in encode_spanish(text))
    assert encode_spanish("©")  # never empty: the model needs at least one token


def test_symbols_are_unique_single_characters_and_seeds_are_known():
    assert len(set(SYMBOLS)) == len(SYMBOLS) and all(len(s) == 1 for s in SYMBOLS)
    assert set(SEED_SPELLING) <= set(SYMBOLS)
