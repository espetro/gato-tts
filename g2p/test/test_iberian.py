"""Readings of common written text in Galician, Basque and Catalan. Written by us; no native speaker has checked them."""
from pathlib import Path

import pytest

from gato_g2p import G2P

DIST = Path(__file__).resolve().parent.parent / "dist"

CASES = [
    ("gl", "O prazo remata o 15/3/2027.", "o prazo remata o quince de marzo de dous mil vinte e sete."),
    ("gl", "Pesa 3 kg.", "pesa tres quilos."),
    ("gl", "Envíao a info@exemplo.gal.", "envíao a info arroba exemplo punto gal."),
    ("gl", "Vive no 3º piso, na 2ª porta.", "vive no terceiro piso, na segunda porta."),
    ("eu", "3. solairuan bizi da, 2. atean.", "hirugarren solairuan bizi da, bigarren atean."),
    ("eu", "Etxeak 45. Gero etorri.", "etxeak berrogeita bost. gero etorri."),
    ("eu", "1. eta 5. eta 6. eta 15. aldiz.", "lehen eta bosgarren eta seigarren eta hamabosgarren aldiz."),
    ("eu", "20. eta 21. eta 25. eta 35. mendea.", "hogeigarren eta hogeita batgarren eta hogeita bosgarren eta hogeita hamabosgarren mendea."),
    ("gl", "Teño 2 casas, 21 mesas e 1 porta.", "teño dúas casas, vinte e unha mesas e unha porta."),
    ("gl", "Hai 200 persoas e 2000 mulleres, 2 libros.", "hai duascentas persoas e dúas mil mulleres, dous libros."),
    ("ca", "Tinc 2 cases i 21 taules.", "tinc dues cases i vint-i-una taules."),
    ("ca", "Són 2 homes, 1 hora i 200 persones.", "són dos homes, una hora i dues-centes persones."),
    ("ca", "Són les 9h30, o la 1h05.", "són les nou i trenta, o la una i cinc."),
    ("gl", "Son as 9h30.", "son as nove e trinta."),
    ("eu", "Argia % 12 igo da.", "argia ehuneko hamabi igo da."),
    ("eu", "Argia %12 igo da.", "argia ehuneko hamabi igo da."),
    ("eu", "Ikusi www.euskadi.eus orria.", "ikusi uve bikoitza uve bikoitza uve bikoitza puntu euskadi puntu eus orria."),
]


@pytest.mark.parametrize("lang,text,reading", CASES)
def test_reading(lang, text, reading):
    assert G2P(DIST / "g2p.wasm", DIST / f"{lang}.pack").words(text) == reading
