"""Dump hardtext-en token chunks (frontend output) so the browser/node runtimes
can synthesize without the Python G2P. usage: make_probe.py out.json [--max N]"""
import json
import sys

from ttseval.suite import load_suite
from ttseval.synth.base import load_synthesizer

out = sys.argv[1]
n = int(sys.argv[sys.argv.index("--max") + 1]) if "--max" in sys.argv else None
w = load_synthesizer("kitten-wasm:int4:1:fp32")
probe = [{"id": u.id, "text": u.text, "chunks": w.token_chunks(u.text)} for u in load_suite("en")[:n]]
json.dump(probe, open(out, "w"))
print(len(probe), "utterances")
