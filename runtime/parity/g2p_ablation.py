"""Ablate the Python reference G2P (kittenml frontend) to quantify what each stage contributes on a suite.
usage: g2p_ablation.py [lang-suite=en]  -> JSON on stdout. Reference = full pipeline (tts_norm, misaki lexicon, CMUdict, BART, spaCy tags).
Arms: no-bart (BART words skipped), no-cmu-bart (no fallback at all), no-tagger (every token tag None/NN-less default)."""
import json, sys
from ttseval.suite import load_suite
from kittenml.kittentts2_tiny import KittenTTS2Tiny
from kittenml.kittentts2_tiny.frontend import english as E
from misaki import en

suite = sys.argv[1] if len(sys.argv) > 1 else "en"
m = KittenTTS2Tiny("KittenML/kitten-tts-2-pico", weights="int4")
fe = m.frontend
g = fe.g2p("en")
fb = g.fallback
orig_bart, orig_cmu = fb._bart, fb._cmu

def run(texts):
    return [fe(t, "en")[0] for t in texts]

texts = [u.text for u in load_suite(suite)]
ref = run(texts)
arms = {}
fb._bart = lambda w: ""
arms["no-bart"] = run(texts)
fb._cmu = lambda w: None
arms["no-cmu-no-bart-wordskip"] = run(texts)
fb._bart, fb._cmu = orig_bart, orig_cmu

# no fallback at all: misaki alone
saved = g.g2p.fallback
g.g2p.fallback = None
arms["no-fallback"] = run(texts)
g.g2p.fallback = saved

# no tagger: spaCy replaced by a tokenizer-only pipeline with tag_ = "" (so tag-keyed branches take DEFAULT)
nlp = g.g2p.nlp
class Tok:
    def __init__(s, t): s.t = t
    def __getattr__(s, k):
        if k == "text": return s.t.text
        if k == "tag_": return "NN" if s.t.is_alpha else (s.t.tag_ if not s.t.is_alpha else "NN")
        if k == "whitespace_": return s.t.whitespace_
        raise AttributeError(k)
orig_tok = en.G2P.tokenize
def tokenize_notag(self, text, tokens, features):
    from misaki.token import MToken
    doc = self.nlp.make_doc(text)
    return [MToken(text=t.text, tag=("CD" if t.like_num else ("." if t.is_punct else ("$" if t.text in "$£€" else "NN"))), whitespace=t.whitespace_,
                   _=MToken.Underscore(is_head=True, num_flags="", prespace=False)) for t in doc]
en.G2P.tokenize = tokenize_notag
arms["no-tagger(all NN)"] = run(texts)
en.G2P.tokenize = orig_tok

res = {"n": len(texts), "arms": {}}
for name, out in arms.items():
    diff = [u.id for u, a, b in zip(load_suite(suite), ref, out) if a != b]
    res["arms"][name] = {"utterances_changed": len(diff), "ids": diff}
print(json.dumps(res, indent=1))
