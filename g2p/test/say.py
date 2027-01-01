"""Reads lines from the standard input and prints their phones as they come: python3 test/say.py <language>"""

import sys

from conftest import engine

g = engine(sys.argv[1])
for line in sys.stdin:
    print(g.ipa(line.rstrip("\n")), flush=True)
