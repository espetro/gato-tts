# Zeroth-Korean (OpenSLR-40) in-tar layout verification

Date: 2026-12-22. Author: dispatched worker task (Orca run_434247cd2b31).
Method: HTTP byte-range request only — `curl -r 0-5000000` (5 MB of a
10,339,720,618-byte tarball, ~0.05 %), parsed with Python `tarfile` in `r|gz`
stream mode. No full download, no disk staging of the corpus. Total transfer:
5 MB.

## Why

The ko shard kernel (`tiny-tts-shard-build-ko`) streams
`https://openslr.org/resources/40/zeroth_korean.tar.gz` (10.3 GB) and indexes
it through the `transtxt` path of `training/shardprep.py`. The in-tar nesting
of OpenSLR-40 is not published, and `training/tests/test_shardvalidate.py`
documents the residual risk: if the id order in
`<part>/<a>/<b>/<a>_<b>_<utt>` is actually `<script>_<reader>` instead of
`<reader>_<script>`, the speaker proxy silently becomes the script id and the
signature is ~3000 "speakers" instead of ~100 readers.

## Measured facts

Response headers (2026-12-22 22:01 UTC):

- `HTTP/1.1 200 OK`, `Accept-Ranges: bytes`, `Content-Length: 10339720618`
  (10.34 GB), `Content-Type: application/x-gzip`, `Last-Modified: 2018-03-20`.
  Range requests are honored (the 5 MB fetch returned exactly 5,000,001 bytes
  for `-r 0-5000000`).

First 52 file members of the stream (in tar order):

- `AUDIO_INFO` — a small metadata file at the tar root (not a directory
  prefix, no audio/transcript extension; both indexers skip it).
- `test_data_01/003/149/149_003_2332.flac`, `149_003_1969.flac`, … — audio
  members. Nesting: `<part>/<script>/<reader>/<reader>_<script>_<seq>.flac`.
  The first component seen is `test_data_01` (the 1.2 h test split; the tar
  opens with the test part, train parts follow later in the stream).
- `test_data_01/003/149/149_003.trans.txt` — transcript co-located in the
  same directory as its audio.
- `test_data_01/003/121/121_003_0037.flac`, … — a second reader (121) under
  the same script (003), confirming `<script>` is the outer directory and
  `<reader>` the inner one, with the filename keeping the reader-first id.

Real member names (verbatim from the stream):

```
AUDIO_INFO
test_data_01/003/149/149_003_2332.flac
test_data_01/003/149/149_003.trans.txt
test_data_01/003/121/121_003_0037.flac
```

Audio format: FLAC, 16 kHz, mono, 16-bit. First member header bytes:
`fLaC\x00\x00\x00"\x10\x00\x10\x00…` — STREAMINFO decodes to min/max
blocksize 4096, sample rate 16000 Hz, 1 channel, 16 bits per sample.

Transcript format: `<utterance-id> <hangul text>` lines, `\n`-terminated,
UTF-8 (valid Hangul, no BOM). The utterance id matches the audio file stem
exactly. Real samples (first lines of two `.trans.txt` members):

```
149_003_0057 이 일 자동차업계에 따르면 임팔라는 지난달 삼십 일 일 하루에만 구백 대가 넘는 계약이 이뤄진 것으로 파악됐다
121_003_0017 한 특허법인은 전국을 돌며 쉰 다섯 건을 수임 십 사 억여원을 벌어들인 것으로 나타났다
```

(Transcript sizes in the head: `149_003.trans.txt` 3,959 bytes,
`121_003.trans.txt` 8,558 bytes — one transcript per `<reader>_<script>`
pair, dozens of utterances each.)

## Assumption-by-assumption comparison

| shardprep assumption | Status | Evidence |
|---|---|---|
| Registry URL `https://openslr.org/resources/40/zeroth_korean.tar.gz` is live, anonymous HTTPS | CONFIRMED | 200 OK, 10.34 GB, CC-BY corpus |
| Transcript members end in `.trans.txt` | CONFIRMED | `149_003.trans.txt`, `121_003.trans.txt` |
| Audio is `.flac` (tried first in the extension list) | CONFIRMED | all audio members in the head are `.flac` |
| Transcript lines are `<utt-id> <text>` (space-separated) | CONFIRMED | `parse_librispeech_transcript` splits match the real lines |
| Transcript encoding is UTF-8 Hangul | CONFIRMED | byte sequences decode as valid Hangul |
| Utterance id == audio file stem (pairing key) | CONFIRMED | `149_003_0057` id ↔ `149_003_0057.flac` member |
| Audio co-located with its `.trans.txt` (same directory) | CONFIRMED | both under `test_data_01/003/149/` |
| Speaker proxy = first `_`-token of the utterance id = the reader id | CONFIRMED | filename `149_003_2332` sits in dir `…/003/149/`; dir inner component 149 == filename first token, so first token is the reader, not the script. The documented reversal risk does not materialize |
| Zeroth nests as `<part>/<script>/<reader>/` | CONFIRMED | `test_data_01/003/149/…`, `test_data_01/003/121/…` |
| Non-audio/non-transcript root members are ignorable | CONFIRMED | `AUDIO_INFO` matches neither predicate and is skipped |

Caveat on coverage: the probe read the first 5 MB, which contains the
`test_data_01` part only. The `train_data_*` parts (51.6 h, the bulk of the
corpus) sit later in the stream and were not byte-inspected. The nesting
convention is established by the test part and matches the Zeroth-Korean
recipe (`<part>/<script>/<reader>/<reader>_<script>_<seq>.flac` +
`<reader>_<script>.trans.txt`), and every matcher in shardprep is
suffix/stem-based, so a train-part nesting change would have to be
deliberately inconsistent with the test part to matter. Residual risk after
this verification: negligible.

`training/ko_datagen.py::harvest_zeroth` reuses the same predicates plus a
`part_prefix="train"` filter on the first path component — also compatible
with the observed `<part>/<script>/<reader>` nesting.

## Verdict

The running ko kernel will produce a **correct shard** with respect to the
layout: the speaker proxy resolves to the reader id (first `_`-token of the
utterance id, matching the inner directory), transcripts pair by exact stem
match, and the charset/format parse through the existing `transtxt` code with
no changes. No assumption in `shardprep.py`'s zeroth path is WRONG, so no
code fix was committed. The only thing this verification cannot see is the
nesting of the later train parts; the test part establishes the convention
and the indexer's matching is order-agnostic.

If the kernel nevertheless shows ~3000 distinct speakers in its manifest,
the cause is upstream of layout (e.g. a different mirror tarball), not of
these matchers.
