"""Hand-judged forms of standard Modern Greek."""
import json
import os
from pathlib import Path

import pytest

from training.ipa_el import PHONEMES, PUNCTUATION, greek_to_ipa, word_to_ipa

WORDS = """
παιδιά peðʝˈa|καρδιά kaɾðʝˈa|για ʝa|γιατί ʝatˈi|κύριος cˈiɾios|άγιος ˈaʝos|κύρια cˈiɾia|μάτια mˈatça|χρόνια xɾˈoɲa
ίδιος ˈiðʝos|ποιος pços|κάποιος kˈapços|τέτοιο tˈetço|ποιότητα piˈotita|διαβάζω ðʝavˈazo|διάβασα ðʝˈavasa|διαφορά ðiafoɾˈa
διάστημα ðiˈastima|διαμάντια ðiamˈandʝa|χρειάζομαι xɾiˈazome|τρία tɾˈia|δουλειά ðuʎˈa|ήλιος ˈiʎos|χιόνι çˈoni|χίλια çˈiʎa
δημόσια ðimˈosia|πλησιάζω plisiˈazo|έπιασε ˈepçase|στρατιώτης stɾatiˈotis|εργαστήρια eɾɣastˈiɾia|ποτήρια potˈiɾʝa|πιάνω pçˈano
πιάνο piˈano|αυτός aftˈos|αύριο ˈavɾio|ευχαριστώ efxaɾistˈo|Ευρώπη evɾˈopi|ευφυής efiˈis|αγκαλιά aŋɡaʎˈa|άγγελος ˈaŋɟelos
άγχος ˈaŋxos|μπαμπάς bambˈas|πέντε pˈende|ντομάτα domˈata|κόσμος kˈozmos|τζάμι ʣˈami|τσάι ʦˈai|κοροϊδεύω koɾoiðˈevo
νεράιδα neɾˈaiða|γυναίκα ʝinˈeka|μια mɲa|μία mˈia|δύο ðˈio|δυο ðʝo|βιβλία vivlˈia|φωτιά fotçˈa|νησιά nisçˈa
κορίτσια koɾˈiʦça|ιατρός iatɾˈos|λιοντάρι ʎondˈaɾi|συγγνώμη siɣnˈomi|πεδιάδα peðiˈaða|Κυριακή ciɾʝacˈi|γωνιά ɣoɲˈa|γωνία ɣonˈia|όμοιος ˈomios
πετράδια petɾˈaðʝa|ασημένιο asimˈeɲo|γυαλιά ʝaʎˈa|διορθώνω ðioɾθˈono|θάλασσα θˈalasa
"""
PAIRS = [p.split() for line in WORDS.strip().splitlines() for p in line.split("|")]


@pytest.mark.parametrize("word,ipa", PAIRS, ids=[p[0] for p in PAIRS])
def test_word(word, ipa):
    assert word_to_ipa(word) == ipa


def test_sentences():
    assert greek_to_ipa("Τι κάνεις;") == "ti kˈanis?"
    assert greek_to_ipa("τ' άλλα κ' εγώ") == "tˈala ceɣˈo"
    assert greek_to_ipa("τους μεγάλους· «ναι»") == 'tuz meɣˈalus; "ne"'
    assert greek_to_ipa("ὁ ἄνθρωπος καὶ ἡ γῆ") == "o ˈanθɾopos ce i ʝˈi"
    assert greek_to_ipa("ο δάσκαλός μου") == "o ðaskalˈoz mu"


def test_only_known_symbols():
    text = "Ξεσκεπάζω την ψυχοφθόρα βδελυγμία! Άγχος, τζίτζικας, μπύρα, γκάζι, αύξηση, ευλογία, Wi-Fi; — Ζωή"
    assert set(greek_to_ipa(text)) <= set(PUNCTUATION) | set(PHONEMES)
    vocab = Path(os.environ.get("KITTEN_DIR", "/Volumes/KeVagiBe/agents/cache/tiny-tts/kitten")) / "pico/vocab.json"
    if vocab.exists():
        assert set(PHONEMES) <= set(json.loads(vocab.read_text()))
