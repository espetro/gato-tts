// Reader for the TG2P1 packed lexicon (tools/pack_g2p.py). Returns Maps: word -> phoneme string.
export function loadPacked(buf) {
  const u8 = buf instanceof Uint8Array ? buf : new Uint8Array(buf);
  if (String.fromCharCode(...u8.subarray(0, 4)) !== 'TG2P' || u8[4] !== 1) throw new Error('not a TG2P1 lexicon');
  const hl = new DataView(u8.buffer, u8.byteOffset + 5, 4).getUint32(0, true);
  const td = new TextDecoder();
  const header = JSON.parse(td.decode(u8.subarray(9, 9 + hl)));
  const syms = header.symbols;
  let pos = 9 + hl;
  const out = { vocab: header.vocab, hetero: header.hetero };
  for (const sec of header.sections) {
    const m = new Map(); const end = pos + sec.bytes; let prev = new Uint8Array(0);
    const key = new Uint8Array(256);
    while (pos < end) {
      const shared = u8[pos++], sl = u8[pos++];
      key.set(prev.subarray(0, shared), 0); key.set(u8.subarray(pos, pos + sl), shared); pos += sl;
      const klen = shared + sl;
      const pl = u8[pos++]; let ps = '';
      for (let i = 0; i < pl; i++) ps += syms[u8[pos + i]];
      pos += pl;
      m.set(td.decode(key.subarray(0, klen)), ps);
      prev = key.slice(0, klen);
    }
    out[sec.name] = m;
  }
  return out;
}
