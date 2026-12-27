"""Indonesian converter: expected forms judged by hand from KBBI-style pronunciation."""
import pytest

from training.ipa_id import PHONEMES, PUNCTUATION, indonesian_to_ipa


@pytest.mark.parametrize("text,ipa", [
    ("saya", "sˈaja"),
    ("rumah", "rˈumah"),
    ("besar", "bəsˈaɾ"),
    ("merah", "mˈeɾah"),
    ("sekolah", "səkˈolah"),
    ("setelah", "sətəlˈah"),
    ("mengenakan", "məŋənˈakan"),
    ("mengenal", "məŋənˈal"),
    ("memesan", "məməsˈan"),
    ("menyewa", "məɲˈewa"),
    ("menembak", "mənˈembaʔ"),
    ("karena", "kaɾˈena"),
    ("oleh", "ˈoleh"),
    ("sumber", "sˈumbəɾ"),
    ("kebebasan", "kəbebˈasan"),
    ("keadaan", "kəadˈaʔan"),
    ("seekor", "səˈekoɾ"),
    ("tidak", "tˈidaʔ"),
    ("sebab", "səbˈap"),
    ("bank", "bˈaŋk"),
    ("mengganggu", "məŋɡˈaŋɡu"),
    ("bukankah", "bukˈankah"),
    ("memainkan", "məmaˈinkan"),
    ("memasukkan", "məmasˈuʔkan"),
    ("dengannya", "dəŋˈanɲa"),
    ("pantai", "pˈantaj"),
    ("pulau", "pˈulaw"),
    ("baik", "bˈaiʔ"),
    ("laut", "lˈaut"),
    ("mencintai", "mənʧintˈai"),
    ("memakai", "məmˈakaj"),
    ("menyelesaikan", "məɲələsˈajkan"),
    ("universitas", "unifeɾsˈitas"),
    ("operasi", "opeɾˈasi"),
    ("akhir", "ˈaxiɾ"),
    ("syarat", "ʃˈaɾat"),
    ("ke Jepang", "kə ʤəpˈaŋ"),
    ("Toko-toko itu , ya ?", "tˈoko tˈoko ˈitu, jˈa?"),
    ("yg dgn", "jaŋ dəŋan"),
    ("é", "ˈe"),
])
def test_words(text, ipa):
    assert indonesian_to_ipa(text) == ipa


def test_only_known_symbols():
    out = indonesian_to_ipa("“Jum'at,” kata Zoë — Québec, Schwarz, x, TV, 3 km, Henry & café…")
    assert set(out) <= set(PHONEMES) | set(PUNCTUATION) | set("0123456789")
