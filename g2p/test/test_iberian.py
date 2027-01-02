"""Readings of common written text in Galician and Basque. Written by us; no native speaker has checked them."""
from pathlib import Path

import pytest

from gato_g2p import G2P

DIST = Path(__file__).resolve().parent.parent / "dist"

CASES = [
    ("gl", "O prazo remata o 15/3/2027.", "o prazo remata o quince de marzo de dous mil vinte e sete."),
    ("gl", "Pesa 3 kg.", "pesa tres quilos."),
    ("gl", "Envíao a info@exemplo.gal.", "envíao a info arroba exemplo punto gal."),
    ("gl", "Vive no 3º piso, na 2ª porta.", "vive no terceiro piso, na segunda porta."),
    ("eu", "Argia % 12 igo da.", "argia ehuneko hamabi igo da."),
    ("eu", "Argia %12 igo da.", "argia ehuneko hamabi igo da."),
    ("eu", "Ikusi www.euskadi.eus orria.", "ikusi uve bikoitza uve bikoitza uve bikoitza puntu euskadi puntu eus orria."),
]


@pytest.mark.parametrize("lang,text,reading", CASES)
def test_reading(lang, text, reading):
    assert G2P(DIST / "g2p.wasm", DIST / f"{lang}.pack").words(text) == reading
