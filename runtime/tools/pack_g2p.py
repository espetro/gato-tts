"""Pack the English G2P lexicon for the browser runtime into one binary (TG2P1).
Sources: misaki us_gold + us_silver (Apache-2.0) and the CMUdict-in-misaki-alphabet fallback shipped with
KittenML/kitten-tts-2-pico, plus its v1 vocab. CMU entries already in gold/silver are dropped (unreachable).
Layout: b"TG2P" u8 version(1) u32le header_len, header JSON (utf8), then per section a front-coded sorted list:
  per entry: u8 shared-prefix-bytes, u8 suffix-bytes, suffix utf8, u8 phoneme-count, phoneme symbol indices (1 byte each).
Header JSON: {symbols:[...], vocab:{...}, hetero:{word:{tag:ps}}, sections:[{name,count,bytes}]}.
usage: pack_g2p.py out.bin"""
import glob, json, os, struct, sys
import misaki

d = os.path.join(os.path.dirname(misaki.__file__), "data")
gold = json.load(open(f"{d}/us_gold.json")); silver = json.load(open(f"{d}/us_silver.json"))
snap = glob.glob(os.path.expanduser("~/.cache/huggingface/hub/models--KittenML--kitten-tts-2-pico/snapshots/*"))[0]
cmu = json.load(open(f"{snap}/g2p/cmu_misaki_us.json"))
vocab = json.load(open(f"{snap}/vocab.json"))
hetero = {k: v for k, v in gold.items() if isinstance(v, dict)}
assert not any(isinstance(v, dict) for v in silver.values()) and not any(isinstance(v, dict) for v in cmu.values())
sections = {
    "gold": {k: v for k, v in gold.items() if not isinstance(v, dict)},
    "silver": silver,
    "cmu": {k: v for k, v in cmu.items() if k not in gold and k not in silver},
}
symbols = sorted({c for s in sections.values() for v in s.values() for c in v})
assert len(symbols) < 256, len(symbols)
sym = {c: i for i, c in enumerate(symbols)}

def encode(items):
    out = bytearray(); prev = b""
    for k in sorted(items, key=lambda x: x.encode()):
        kb = k.encode(); n = 0
        while n < min(len(prev), len(kb), 255) and prev[n] == kb[n]: n += 1
        suf = kb[n:]; ps = items[k]
        assert len(suf) < 256 and len(ps) < 256, k
        out += bytes([n, len(suf)]) + suf + bytes([len(ps)]) + bytes(sym[c] for c in ps)
        prev = kb
    return bytes(out)

blobs = {n: encode(s) for n, s in sections.items()}
header = json.dumps({"symbols": symbols, "vocab": vocab, "hetero": hetero,
                     "sections": [{"name": n, "count": len(sections[n]), "bytes": len(blobs[n])} for n in sections]},
                    ensure_ascii=False, separators=(",", ":")).encode()
with open(sys.argv[1], "wb") as f:
    f.write(b"TG2P" + bytes([1]) + struct.pack("<I", len(header)) + header + b"".join(blobs.values()))
print({n: (len(s), len(blobs[n])) for n, s in sections.items()}, "hetero", len(hetero), "header", len(header))
