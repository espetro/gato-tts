// Text -> phoneme chunks -> token id chunks, the JS twin of kittenml's Frontend for English (phonemizer v1).
// Pipeline: normalize -> lexicon G2P (misaki port) -> CMUdict fallback -> FOLD + vocab filter -> chunking.
import { normalize } from './normalize.mjs';
import { G2P } from './misaki.mjs';
import { tokenize } from './tokenizer.mjs';

const MAX_PHON = 350;
const SENT_MULTI = /(?<=[.!?…।])\s+|(?<=[。！？])/;
const FOLD = { '\u032a': '', '\u0329': '', '\u030d': '', '\u032f': '', '\u026d': 'l', '\u026b': 'l', '\u0275': '\u00f8', '\u03b5': '\u025b',
  '\u0005': '', '\u0006': '', '\u0007': '', '\u0008': '', '{': '', '}': '', '[': '', ']': '', '\u00bf': '', '\u00a1': '', '\u202f': ' ' };
const END_TOKEN = 10;

function* wrap(ps) {
  while ([...ps].length > MAX_PHON) {
    let cut = ps.lastIndexOf(' ', MAX_PHON - 1);
    if (!(cut > 0)) cut = MAX_PHON;
    yield ps.slice(0, cut);
    ps = ps.slice(cut).trim();
  }
  if (ps) yield ps;
}

export class EnglishFrontend {
  // data: loadPacked() result (tools/pack_g2p.py); bart: optional (word)=>phonemes for words CMUdict lacks
  constructor(data, { bart = null } = {}) {
    this.vocab = { ...data.vocab }; delete this.vocab['\u0289'];       // v1 vocab, as in training
    this.cmu = data.cmu;                                              // Map
    this.bart = bart;
    this.report = { fallback: [], skipped: [] };
    this.g2p = new G2P({ data, tokenize, unk: '', fallback: (tk) => this.fallback(tk) });
  }
  cmuWord(word) {
    const w = word.toLowerCase();
    if (this.cmu.has(w)) return this.cmu.get(w);
    if (w.endsWith("'s") && this.cmu.has(w.slice(0, -2))) {
      const stem = this.cmu.get(w.slice(0, -2)), l = stem.at(-1);
      return stem + ('ptkfθ'.includes(l) ? 's' : 'szʃʒʧʤ'.includes(l) ? 'ᵻz' : 'z');
    }
    return null;
  }
  fallbackWord(word, sources) {
    let ps = this.cmuWord(word);
    if (ps == null && word.includes('-')) return word.split('-').filter(Boolean).map((p) => this.fallbackWord(p, sources)).join(' ');
    if (ps != null) { sources.add('CMUdict'); return ps; }
    sources.add('BART');
    if (!this.bart) return '';
    return this.bart(word).replaceAll('ɾ', 'T').replaceAll('ʔ', 't');
  }
  fallback(tk) {
    const TRANSLIT = { 'ø': 'o', 'Ø': 'O', 'ß': 'ss', 'æ': 'ae', 'Æ': 'AE', 'œ': 'oe', 'Œ': 'OE', 'ł': 'l', 'Ł': 'L', 'đ': 'd', 'Đ': 'D', '’': "'" };
    let t = [...tk.text].map((c) => TRANSLIT[c] ?? c).join('').normalize('NFKD').replace(/\p{M}/gu, '');
    const DIGITS = 'zero one two three four five six seven eight nine'.split(' ');
    const out = [], sources = new Set();
    for (const m of t.matchAll(/(\d+)|([A-Za-z'\-.]+)|(.)/gsu)) {
      if (m[1]) out.push([...m[1]].map((d) => this.fallbackWord(DIGITS[+d], sources)).join(' '));
      else if (m[2] && m[2].replace(/^['\-.]+|['\-.]+$/g, '')) out.push(this.fallbackWord(m[2].replace(/^['\-.]+|['\-.]+$/g, ''), sources));
      else if (m[3] && m[3].trim()) this.report.skipped.push(m[3]);
    }
    const ps = out.filter(Boolean).join(' ');
    if (!ps) { this.report.skipped.push(tk.text); return null; }
    this.report.fallback.push([tk.text, ps, [...sources].sort().join('+')]);
    return ps;
  }
  g2pText(text, norm = true) {
    const t = norm ? normalize(text) : text;
    this.report = { fallback: [], skipped: [] };
    let ps = this.g2p.run(t).phonemes.trim();
    for (const [a, b] of Object.entries(FOLD)) if (ps.includes(a)) ps = ps.replaceAll(a, b);
    ps = [...ps].filter((c) => Object.hasOwn(this.vocab, c)).join('');
    return { text: t, phonemes: ps, report: this.report };
  }
  /** text -> phoneme chunk strings (what the Python Frontend returns as chunks) */
  phonemize(text) {
    text = text || '';
    const whole = this.g2pText(text);
    if ([...whole.phonemes].length <= MAX_PHON) return whole.phonemes ? [whole.phonemes] : [];
    const chunks = []; let cur = '';
    for (const sent of whole.text.split(SENT_MULTI)) {
      if (!sent.trim()) continue;
      const r = this.g2pText(sent, false);
      for (const ps of wrap(r.phonemes)) {
        if (cur && [...cur].length + 1 + [...ps].length > MAX_PHON) { chunks.push(cur); cur = ps; } else cur = `${cur} ${ps}`.trim();
      }
    }
    if (cur) chunks.push(cur);
    return chunks;
  }
  tokens(phonemes) {
    const ids = [];
    for (const ch of phonemes) {
      if (Object.hasOwn(this.vocab, ch)) ids.push(this.vocab[ch]);
      else if (ch === '(' || ch === ')') ids.push(this.vocab[',']);
    }
    return [0, ...ids, END_TOKEN, 0];
  }
  /** text -> token-id chunks ready for KittenRuntime.stream */
  chunks(text) { return this.phonemize(text).map((p) => this.tokens(p)); }
}
