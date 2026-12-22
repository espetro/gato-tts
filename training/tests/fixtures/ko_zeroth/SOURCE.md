# ko_zeroth fixtures

Three utterance clips harvested from `zeroth_korean.tar.gz` (OpenSLR-40,
https://openslr.org/resources/40/zeroth_korean.tar.gz) by HTTP byte-range
(`curl -r 0-60000000`, stream-decompressed until the members appeared).

- Corpus: zeroth-korean, CC BY 4.0 — see docs/provenance-register.md row
  `zeroth-korean` (accepted-with-attribution).
- Members: `test_data_01/003/149/149_003_<seq>.flac` + transcript lines in
  `test_data_01/003/149/149_003.trans.txt` (`<utt-id> <hangul text>`).
- Audio: FLAC 16 kHz mono 16-bit, durations 6.2-10.8 s.
- `manifest.jsonl` holds absolute paths captured on the harvesting machine;
  tests rewrite `path` to the fixture-relative location at run time.
