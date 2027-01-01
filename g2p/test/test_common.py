"""Common written text in Catalan: abbreviations, addresses and domains."""

from pathlib import Path

import pytest

from gato_g2p import G2P

DIST = Path(__file__).resolve().parents[1] / "dist"

CASES = {
    "El Dr. García viu a l'Av. Diagonal, c/ Major, etc.": "el doctor garcía viu a l'avinguda diagonal, carrer major, etcètera.",
    "Visita www.gencat.cat o exemple.org/ajuda.": "visita ve doble ve doble ve doble punt gencat punt cat o exemple punt org barra ajuda.",
    "Mira https://exemple.com/informe.pdf avui.": "mira exemple punt com barra informe punt pe de efa avui.",
    "Escriu a info@exemple.cat.": "escriu a info arrova exemple punt cat.",
    "El gat és aquí.Com vols.": "el gat és aquí.com vols.",
}


@pytest.fixture(scope="module")
def reader():
    return G2P(DIST / "g2p.wasm", DIST / "ca.pack")


@pytest.mark.parametrize("text", CASES)
def test_common_text(reader, text):
    assert reader.words(text) == CASES[text]
