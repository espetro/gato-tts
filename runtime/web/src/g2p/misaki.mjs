// English lexicon G2P: JS port of misaki's en.G2P (Apache-2.0, hexgrad/misaki) as used by the Kitten frontend
// (US English, no spaCy: tokenisation and tags come from tokenizer.mjs). Feature markup ([text](/ps/)) and
// per-token stress overrides are not supported: the Kitten frontend never emits them.
import { cardinal, ordinal, year as yearWords, decimal } from './numwords.mjs';

const DIPHTHONGS = new Set([...'AIOQWYʤʧ']);
const stressWeight = (ps) => (ps ? [...ps].reduce((a, c) => a + (DIPHTHONGS.has(c) ? 2 : 1), 0) : 0);
const STRESSES = 'ˌˈ', PRIMARY = 'ˈ', SECONDARY = 'ˌ';
const VOWELS = new Set([...'AIOQWYaiuæɑɒɔəɛɜɪʊʌᵻ']);
const CONSONANTS = new Set([...'bdfhjklmnpstvwzðŋɡɹɾʃʒʤʧθ']);
const US_TAUS = new Set([...'AIOWYiuæɑəɛɪɹʊʌ']);
const PUNCTS = new Set([...';:,.!?—…"“”']);
const NON_QUOTE_PUNCTS = new Set([...PUNCTS].filter((p) => !'"“”'.includes(p)));
const PUNCT_TAGS = new Set(['.', ',', '-LRB-', '-RRB-', '``', '""', "''", ':', '$', '#', 'NFP']);
const PUNCT_TAG_PHONEMES = { '-LRB-': '(', '-RRB-': ')', '``': String.fromCharCode(8220), '""': String.fromCharCode(8221), "''": String.fromCharCode(8221) };
const SUBTOKEN_JUNKS = new Set([...`',-._‘’/`]);
const CURRENCIES = { $: ['dollar', 'cent'], '£': ['pound', 'pence'], '€': ['euro', 'cent'] };
const ORDINALS = new Set(['st', 'nd', 'rd', 'th']);
const ADD_SYMBOLS = { '.': 'dot', '/': 'slash' };
const SYMBOLS = { '%': 'percent', '&': 'and', '+': 'plus', '@': 'at' };
const isLexOrd = (c) => { const o = c.codePointAt(0); return o === 39 || o === 45 || (o >= 65 && o <= 90) || (o >= 97 && o <= 122); };
const isAlpha = (s) => s.length > 0 && /^\p{L}+$/u.test(s);
const isDigit = (s) => /^[0-9]+$/.test(s);
const lower = (s) => s.toLowerCase();
const upper = (s) => s.toUpperCase();
const capitalize = (s) => (s ? upper(s[0]) + lower(s.slice(1)) : s);

const SUBTOKEN_RE = /^['‘’]+|\p{Lu}(?=\p{Lu}\p{Ll})|(?:^-)?(?:\d?[,.]?\d)+|[-_]+|['‘’]{2,}|\p{L}*?(?:['‘’]\p{L})*?\p{Ll}(?=\p{Lu})|\p{L}+(?:['‘’]\p{L})*|[^-_\p{L}'‘’\d]|['‘’]+$/gu;
export const subtokenize = (w) => w.match(SUBTOKEN_RE) || [];

export function applyStress(ps, stress) {
  if (ps == null) return ps;
  const restress = (s) => {
    const a = [...s];
    const moves = new Map();
    a.forEach((p, i) => {
      if (STRESSES.includes(p)) { let j = i; while (j < a.length && !VOWELS.has(a[j])) j++; moves.set(i, j); }
    });
    const keyed = a.map((p, i) => [moves.has(i) ? moves.get(i) - 0.5 : i, i, p]);
    keyed.sort((x, y) => x[0] - y[0] || x[1] - y[1]);
    return keyed.map((k) => k[2]).join('');
  };
  const hasAny = (s, set) => [...s].some((c) => set.has(c));
  const noStress = (s) => !(s.includes('ˌ') || s.includes('ˈ'));
  if (stress == null) return ps;
  if (stress < -1) return ps.replaceAll(PRIMARY, '').replaceAll(SECONDARY, '');
  if (stress === -1 || ((stress === 0 || stress === -0.5) && ps.includes(PRIMARY))) return ps.replaceAll(SECONDARY, '').replaceAll(PRIMARY, SECONDARY);
  if ((stress === 0 || stress === 0.5 || stress === 1) && noStress(ps)) {
    if (!hasAny(ps, VOWELS)) return ps;
    return restress(SECONDARY + ps);
  }
  if (stress >= 1 && !ps.includes(PRIMARY) && ps.includes(SECONDARY)) return ps.replaceAll(SECONDARY, PRIMARY);
  if (stress > 1 && noStress(ps)) {
    if (!hasAny(ps, VOWELS)) return ps;
    return restress(PRIMARY + ps);
  }
  return ps;
}

// misaki grows each dictionary with Capitalized/lowercase variants of every key; we derive them on lookup
// instead of materialising them (halves memory). Same result: a real key always wins over a derived one.
class Lex {
  constructor(main, extra = null) { this.main = main; this.extra = extra; }
  base(k) { const e = this.extra ? this.extra.get(k) : undefined; return e !== undefined ? e : this.main.get(k); }
  get(k) {
    const v = this.base(k);
    if (v !== undefined || [...k].length < 2) return v;
    const lw = lower(k), cw = capitalize(k);
    if (k === cw && k !== lw) return this.base(lw);
    if (k === lw && k !== cw) return this.base(cw);
    return undefined;
  }
  has(k) { return this.get(k) !== undefined; }
}

const has = (o, k) => Object.prototype.hasOwnProperty.call(o, k);

export class Lexicon {
  constructor(data) {
    this.golds = new Lex(data.gold, new Map(Object.entries(data.hetero)));
    this.silvers = new Lex(data.silver);
    this.capStresses = [0.5, 2];
  }
  getNNP(word) {
    const ps = [];
    for (const c of word) if (/\p{L}/u.test(c)) { const p = this.golds.get(upper(c)); if (p == null) return [null, null]; ps.push(p); }
    const joined = applyStress(ps.join(''), 0);
    const i = joined.lastIndexOf(SECONDARY);
    const out = i < 0 ? joined : joined.slice(0, i) + PRIMARY + joined.slice(i + 1);
    return [out, 3];
  }
  static parentTag(tag) {
    if (tag == null) return tag;
    if (tag.startsWith('VB')) return 'VERB';
    if (tag.startsWith('NN')) return 'NOUN';
    if (tag.startsWith('ADV') || tag.startsWith('RB')) return 'ADV';
    if (tag.startsWith('ADJ') || tag.startsWith('JJ')) return 'ADJ';
    return tag;
  }
  getSpecialCase(word, tag, stress, ctx) {
    if (tag === 'ADD' && has(ADD_SYMBOLS, word)) return this.lookup(ADD_SYMBOLS[word], null, -0.5, ctx);
    if (has(SYMBOLS, word)) return this.lookup(SYMBOLS[word], null, null, ctx);
    if (word.replace(/^\.+|\.+$/g, '').includes('.') && isAlpha(word.replaceAll('.', '')) && Math.max(...word.split('.').map((x) => x.length)) < 3) return this.getNNP(word);
    if (word === 'a' || word === 'A') return [tag === 'DT' ? 'ɐ' : 'ˈA', 4];
    if (word === 'am' || word === 'Am' || word === 'AM') {
      if (tag.startsWith('NN')) return this.getNNP(word);
      if (ctx.futureVowel == null || word !== 'am' || (stress && stress > 0)) return [this.golds.get('am'), 4];
      return ['ɐm', 4];
    }
    if (word === 'an' || word === 'An' || word === 'AN') {
      if (word === 'AN' && tag.startsWith('NN')) return this.getNNP(word);
      return ['ɐn', 4];
    }
    if (word === 'I' && tag === 'PRP') return [SECONDARY + 'I', 4];
    if ((word === 'by' || word === 'By' || word === 'BY') && Lexicon.parentTag(tag) === 'ADV') return ['bˈI', 4];
    if (word === 'to' || word === 'To' || (word === 'TO' && (tag === 'TO' || tag === 'IN'))) {
      return [ctx.futureVowel == null ? this.golds.get('to') : ctx.futureVowel === false ? 'tə' : 'tʊ', 4];
    }
    if (word === 'in' || word === 'In' || (word === 'IN' && tag !== 'NNP')) {
      const st = (ctx.futureVowel == null || tag !== 'IN') ? PRIMARY : '';
      return [st + 'ɪn', 4];
    }
    if (word === 'the' || word === 'The' || (word === 'THE' && tag === 'DT')) return [ctx.futureVowel === true ? 'ði' : 'ðə', 4];
    if (tag === 'IN' && /^vs\.?$/i.test(word)) return this.lookup('versus', null, null, ctx);
    if (word === 'used' || word === 'Used' || word === 'USED') {
      if ((tag === 'VBD' || tag === 'JJ') && ctx.futureTo) return [this.golds.get('used').VBD, 4];
      return [this.golds.get('used').DEFAULT, 4];
    }
    return [null, null];
  }
  isKnown(word, tag) {
    if (this.golds.has(word) || has(SYMBOLS, word) || this.silvers.has(word)) return true;
    if (!isAlpha(word) || ![...word].every(isLexOrd)) return false;
    if ([...word].length === 1) return true;
    if (word === upper(word) && this.golds.has(lower(word))) return true;
    return word.slice(1) === upper(word.slice(1));
  }
  lookup(word, tag, stress, ctx) {
    let isNNP = null;
    if (word === upper(word) && !this.golds.has(word)) { word = lower(word); isNNP = tag === 'NNP'; }
    let ps = this.golds.get(word) ?? null, rating = 4;
    if (ps == null && !isNNP) { ps = this.silvers.get(word) ?? null; rating = 3; }
    if (ps != null && typeof ps === 'object') {
      if (ctx && ctx.futureVowel == null && has(ps, 'None')) tag = 'None';
      else if (!has(ps, tag)) tag = Lexicon.parentTag(tag);
      ps = has(ps, tag) ? ps[tag] : ps.DEFAULT;
    }
    if (ps == null || (isNNP && !ps.includes(PRIMARY))) {
      const [p2, r2] = this.getNNP(word);
      if (p2 != null) return [p2, r2];
    }
    return [applyStress(ps, stress), rating];
  }
  _s(stem) {
    if (!stem) return null;
    const l = [...stem].pop();
    if ('ptkfθ'.includes(l)) return stem + 's';
    if ('szʃʒʧʤ'.includes(l)) return stem + 'ᵻz';
    return stem + 'z';
  }
  stemS(word, tag, stress, ctx) {
    if (word.length < 3 || !word.endsWith('s')) return [null, null];
    let stem;
    if (!word.endsWith('ss') && this.isKnown(word.slice(0, -1), tag)) stem = word.slice(0, -1);
    else if ((word.endsWith("'s") || (word.length > 4 && word.endsWith('es') && !word.endsWith('ies'))) && this.isKnown(word.slice(0, -2), tag)) stem = word.slice(0, -2);
    else if (word.length > 4 && word.endsWith('ies') && this.isKnown(word.slice(0, -3) + 'y', tag)) stem = word.slice(0, -3) + 'y';
    else return [null, null];
    const [ps, rating] = this.lookup(stem, tag, stress, ctx);
    return [this._s(ps), rating];
  }
  _ed(stem) {
    if (!stem) return null;
    const a = [...stem], l = a[a.length - 1];
    if ('pkfθʃsʧ'.includes(l)) return stem + 't';
    if (l === 'd') return stem + 'ᵻd';
    if (l !== 't') return stem + 'd';
    if (a.length < 2) return stem + 'ɪd';
    if (US_TAUS.has(a[a.length - 2])) return a.slice(0, -1).join('') + 'ɾᵻd';
    return stem + 'ᵻd';
  }
  stemEd(word, tag, stress, ctx) {
    if (word.length < 4 || !word.endsWith('d')) return [null, null];
    let stem;
    if (!word.endsWith('dd') && this.isKnown(word.slice(0, -1), tag)) stem = word.slice(0, -1);
    else if (word.length > 4 && word.endsWith('ed') && !word.endsWith('eed') && this.isKnown(word.slice(0, -2), tag)) stem = word.slice(0, -2);
    else return [null, null];
    const [ps, rating] = this.lookup(stem, tag, stress, ctx);
    return [this._ed(ps), rating];
  }
  _ing(stem) {
    if (!stem) return null;
    const a = [...stem];
    if (a.length > 1 && a[a.length - 1] === 't' && US_TAUS.has(a[a.length - 2])) return a.slice(0, -1).join('') + 'ɾɪŋ';
    return stem + 'ɪŋ';
  }
  stemIng(word, tag, stress, ctx) {
    if (word.length < 5 || !word.endsWith('ing')) return [null, null];
    let stem;
    if (word.length > 5 && this.isKnown(word.slice(0, -3), tag)) stem = word.slice(0, -3);
    else if (this.isKnown(word.slice(0, -3) + 'e', tag)) stem = word.slice(0, -3) + 'e';
    else if (word.length > 5 && /([bcdgklmnprstvxz])\1ing$|cking$/.test(word) && this.isKnown(word.slice(0, -4), tag)) stem = word.slice(0, -4);
    else return [null, null];
    const [ps, rating] = this.lookup(stem, tag, stress, ctx);
    return [this._ing(ps), rating];
  }
  getWord(word, tag, stress, ctx) {
    let [ps, rating] = this.getSpecialCase(word, tag, stress, ctx);
    if (ps != null) return [ps, rating];
    const wl = lower(word);
    if ([...word].length > 1 && isAlpha(word.replaceAll("'", '')) && word !== wl && (tag !== 'NNP' || word.length > 7)
      && !this.golds.has(word) && !this.silvers.has(word) && (word === upper(word) || word.slice(1) === lower(word.slice(1)))
      && (this.golds.has(wl) || this.silvers.has(wl) || [this.stemS, this.stemEd, this.stemIng].some((fn) => fn.call(this, wl, tag, stress, ctx)[0]))) {
      word = wl;
    }
    if (this.isKnown(word, tag)) return this.lookup(word, tag, stress, ctx);
    if (word.endsWith("s'") && this.isKnown(word.slice(0, -2) + "'s", tag)) return this.lookup(word.slice(0, -2) + "'s", tag, stress, ctx);
    if (word.endsWith("'") && this.isKnown(word.slice(0, -1), tag)) return this.lookup(word.slice(0, -1), tag, stress, ctx);
    let r = this.stemS(word, tag, stress, ctx);
    if (r[0] != null) return r;
    r = this.stemEd(word, tag, stress, ctx);
    if (r[0] != null) return r;
    r = this.stemIng(word, tag, stress == null ? 0.5 : stress, ctx);
    if (r[0] != null) return r;
    return [null, null];
  }
  static isCurrency(word) {
    if (!word.includes('.')) return true;
    if (word.split('.').length - 1 > 1) return false;
    const cents = word.split('.')[1];
    return cents.length < 3;
  }
  getNumber(word, currency, isHead) {
    const sm = /[a-z']+$/.exec(word);
    const suffix = sm ? sm[0] : null;
    if (suffix) word = word.slice(0, -suffix.length);
    const result = [];
    if (word.startsWith('-')) { result.push(this.lookup('minus', null, null, null)); word = word.slice(1); }
    const extendNum = (num, first = true, escape = false) => {
      const splits = (escape ? num : cardinal(num)).split(/[^a-z]+/);
      splits.forEach((w) => {
        if (w !== 'and') result.push(this.lookup(w, null, w === 'point' ? -2 : null, null));
      });
    };
    if (isDigit(word) && ORDINALS.has(suffix)) extendNum(ordinal(word), true, true);
    else if (!result.length && word.length === 4 && !has(CURRENCIES, currency) && isDigit(word)) extendNum(yearWords(Number(word)), true, true);
    else if (!isHead && !word.includes('.')) {
      const num = word.replaceAll(',', '');
      if (num[0] === '0' || num.length > 3) [...num].forEach((n) => extendNum(n, false));
      else if (num.length === 3 && !num.endsWith('00')) {
        extendNum(num[0]);
        if (num[1] === '0') { result.push(this.lookup('O', null, -2, null)); extendNum(num[2], false); }
        else extendNum(num.slice(1), false);
      } else extendNum(num);
    } else if (word.split('.').length - 1 > 1 || !isHead) {
      let first = true;
      for (const num of word.replaceAll(',', '').split('.')) {
        if (!num) { /* skip */ } else if (num[0] === '0' || (num.length !== 2 && [...num.slice(1)].some((n) => n !== '0'))) [...num].forEach((n) => extendNum(n, false));
        else extendNum(num, first);
        first = false;
      }
    } else if (has(CURRENCIES, currency) && Lexicon.isCurrency(word)) {
      let pairs = word.replaceAll(',', '').split('.').slice(0, 2).map((n, i) => [n ? parseInt(n, 10) : 0, CURRENCIES[currency][i]]);
      if (pairs.length > 1) { if (pairs[1][0] === 0) pairs = pairs.slice(0, 1); else if (pairs[0][0] === 0) pairs = pairs.slice(1); }
      pairs.forEach(([num, unit], i) => {
        if (i > 0) result.push(this.lookup('and', null, null, null));
        extendNum(num, i === 0);
        result.push(Math.abs(num) !== 1 && unit !== 'pence' ? this.stemS(unit + 's', null, null, null) : this.lookup(unit, null, null, null));
      });
    } else {
      let w;
      if (isDigit(word)) w = cardinal(word);
      else if (!word.includes('.')) w = ORDINALS.has(suffix) ? ordinal(word.replaceAll(',', '')) : cardinal(word.replaceAll(',', ''));
      else {
        w = word.replaceAll(',', '');
        w = w[0] === '.' ? 'point ' + [...w.slice(1)].map((n) => cardinal(n)).join(' ') : decimal(w);
      }
      extendNum(w, true, true);
    }
    if (!result.length) return [null, null];
    const ps = result.map((r) => r[0]).join(' ');
    const rating = Math.min(...result.map((r) => r[1]));
    if (suffix === 's' || suffix === "'s") return [this._s(ps), rating];
    if (suffix === 'ed' || suffix === "'d") return [this._ed(ps), rating];
    if (suffix === 'ing') return [this._ing(ps), rating];
    return [ps, rating];
  }
  appendCurrency(ps, currency) {
    if (!currency) return ps;
    const c = CURRENCIES[currency];
    const cur = c ? this.stemS(c[0] + 's', null, null, null)[0] : null;
    return cur ? `${ps} ${cur}` : ps;
  }
  static isNumber(word, isHead) {
    if ([...word].every((c) => !isDigit(c))) return false;
    for (const s of ['ing', "'d", 'ed', "'s", ...ORDINALS, 's']) if (word.endsWith(s)) { word = word.slice(0, -s.length); break; }
    return [...word].every((c, i) => isDigit(c) || ',.'.includes(c) || (isHead && i === 0 && c === '-'));
  }
  call(tk, ctx) {
    let word = (tk.alias ?? tk.text).replaceAll(String.fromCharCode(8216), "'").replaceAll(String.fromCharCode(8217), "'").normalize('NFKC');
    const stress = word === lower(word) ? null : this.capStresses[word === upper(word) ? 1 : 0];
    const [ps, rating] = this.getWord(word, tk.tag, stress, ctx);
    if (ps != null) return [applyStress(this.appendCurrency(ps, tk.currency), null), rating];
    if (Lexicon.isNumber(word, tk.isHead)) {
      const [p, r] = this.getNumber(word, tk.currency, tk.isHead);
      return [p, r];
    }
    return [null, null];
  }
}

const newTok = (text, tag, whitespace) => ({ text, tag, whitespace, phonemes: null, alias: null, isHead: true, currency: null, prespace: false, rating: null });

function mergeTokens(tokens, unk = null) {
  let phonemes = null;
  if (unk != null) {
    phonemes = '';
    for (const tk of tokens) {
      if (tk.prespace && phonemes && !/\s$/.test(phonemes) && tk.phonemes) phonemes += ' ';
      phonemes += tk.phonemes == null ? unk : tk.phonemes;
    }
  }
  const score = (tk) => [...tk.text].reduce((a, c) => a + (c === lower(c) ? 1 : 2), 0);
  let best = tokens[0];
  for (const t of tokens) if (score(t) > score(best)) best = t;
  const ratings = tokens.map((t) => t.rating);
  const currencies = tokens.map((t) => t.currency).filter((c) => c != null);
  return {
    text: tokens.slice(0, -1).map((t) => t.text + t.whitespace).join('') + tokens[tokens.length - 1].text,
    tag: best.tag, whitespace: tokens[tokens.length - 1].whitespace, phonemes, alias: null, isHead: tokens[0].isHead,
    currency: currencies.length ? currencies.sort().pop() : null, prespace: tokens[0].prespace,
    rating: ratings.includes(null) ? null : Math.min(...ratings),
  };
}

function retokenize(tokens) {
  const words = [];
  let currency = null;
  tokens.forEach((token, i) => {
    let tks;
    if (token.alias == null && token.phonemes == null) {
      tks = subtokenize(token.text).map((t) => newTok(t, token.tag, ''));
      if (!tks.length) tks = [newTok(token.text, token.tag, '')];
    } else tks = [token];
    tks[tks.length - 1].whitespace = token.whitespace;
    tks.forEach((tk, j) => {
      if (tk.alias != null || tk.phonemes != null) { /* keep */ }
      else if (tk.tag === '$' && has(CURRENCIES, tk.text)) { currency = tk.text; tk.phonemes = ''; tk.rating = 4; }
      else if (tk.tag === ':' && (tk.text === '-' || tk.text === '–')) { tk.phonemes = '—'; tk.rating = 3; }
      else if (PUNCT_TAGS.has(tk.tag) && ![...tk.text].every((c) => { const o = lower(c).charCodeAt(0); return o >= 97 && o <= 122; })) {
        tk.phonemes = has(PUNCT_TAG_PHONEMES, tk.tag) ? PUNCT_TAG_PHONEMES[tk.tag] : [...tk.text].filter((c) => PUNCTS.has(c)).join('');
        tk.rating = 4;
      } else if (currency != null) {
        if (tk.tag !== 'CD') currency = null;
        else if (j + 1 === tks.length && (i + 1 === tokens.length || tokens[i + 1].tag !== 'CD')) tk.currency = currency;
      } else if (j > 0 && j < tks.length - 1 && tk.text === '2' && /^\p{L}+$/u.test(tks[j - 1].text.slice(-1) + tks[j + 1].text[0])) tk.alias = 'to';
      if (tk.alias != null || tk.phonemes != null) words.push(tk);
      else if (words.length && Array.isArray(words[words.length - 1]) && !words[words.length - 1].at(-1).whitespace) { tk.isHead = false; words[words.length - 1].push(tk); }
      else words.push(tk.whitespace ? tk : [tk]);
    });
  });
  return words.map((w) => (Array.isArray(w) && w.length === 1 ? w[0] : w));
}

function tokenContext(ctx, ps, token) {
  let vowel = ctx.futureVowel;
  if (ps) for (const c of ps) if (VOWELS.has(c) || CONSONANTS.has(c) || NON_QUOTE_PUNCTS.has(c)) { vowel = NON_QUOTE_PUNCTS.has(c) ? null : VOWELS.has(c); break; }
  const futureTo = token.text === 'to' || token.text === 'To' || (token.text === 'TO' && (token.tag === 'TO' || token.tag === 'IN'));
  return { futureVowel: vowel, futureTo };
}

function resolveTokens(tokens) {
  const text = tokens.slice(0, -1).map((t) => t.text + t.whitespace).join('') + tokens.at(-1).text;
  const kinds = new Set([...text].filter((c) => !SUBTOKEN_JUNKS.has(c)).map((c) => (isAlpha(c) ? 0 : isDigit(c) ? 1 : 2)));
  const prespace = text.includes(' ') || text.includes('/') || kinds.size > 1;
  tokens.forEach((tk, i) => {
    if (tk.phonemes == null) {
      if (i === tokens.length - 1 && NON_QUOTE_PUNCTS.has(tk.text)) { tk.phonemes = tk.text; tk.rating = 3; }
      else if ([...tk.text].every((c) => SUBTOKEN_JUNKS.has(c))) { tk.phonemes = ''; tk.rating = 3; }
    } else if (i > 0) tk.prespace = prespace;
  });
  if (prespace) return;
  let indices = tokens.map((tk, i) => [tk.phonemes ? tk.phonemes.includes(PRIMARY) : false, stressWeight(tk.phonemes), i, tk.phonemes]).filter((x) => x[3]).map((x) => x.slice(0, 3));
  if (indices.length === 2 && [...tokens[indices[0][2]].text].length === 1) {
    const i = indices[1][2];
    tokens[i].phonemes = applyStress(tokens[i].phonemes, -0.5);
    return;
  }
  const nPrimary = indices.reduce((a, [b]) => a + (b ? 1 : 0), 0);
  if (indices.length < 2 || nPrimary <= Math.floor((indices.length + 1) / 2)) return;
  indices.sort((a, b) => (a[0] - b[0]) || (a[1] - b[1]) || (a[2] - b[2]));
  for (const [, , i] of indices.slice(0, Math.floor(indices.length / 2))) tokens[i].phonemes = applyStress(tokens[i].phonemes, -0.5);
}

export class G2P {
  // tokenize(text) -> [{text, tag, whitespace}]; fallback(text) -> phonemes|null (CMUdict/BART style hook)
  constructor({ data, tokenize, fallback = null, unk = '' }) {
    this.lexicon = new Lexicon(data); this.tokenize = tokenize; this.fallback = fallback; this.unk = unk;
  }
  run(text) {
    const toks = this.tokenize(text).map((t) => newTok(t.text, t.tag, t.whitespace));
    // fold_left: tokens flagged non-head merge into the previous token (never set for plain text)
    const words = retokenize(toks);
    let ctx = { futureVowel: null, futureTo: false };
    for (let i = words.length - 1; i >= 0; i--) {
      const w = words[i];
      if (!Array.isArray(w)) {
        if (w.phonemes == null) [w.phonemes, w.rating] = this.lexicon.call(w, ctx);
        if (w.phonemes == null && this.fallback) { const p = this.fallback(w); w.phonemes = p ?? null; }
        ctx = tokenContext(ctx, w.phonemes, w);
        continue;
      }
      let left = 0, right = w.length, shouldFallback = false;
      while (left < right) {
        const part = w.slice(left, right);
        const tk = part.some((t) => t.alias != null || t.phonemes != null) ? null : mergeTokens(part);
        const [ps, rating] = tk == null ? [null, null] : this.lexicon.call(tk, ctx);
        if (ps != null) {
          w[left].phonemes = ps; w[left].rating = rating;
          for (const x of w.slice(left + 1, right)) { x.phonemes = ''; x.rating = rating; }
          ctx = tokenContext(ctx, ps, tk);
          right = left; left = 0;
        } else if (left + 1 < right) left++;
        else {
          right--;
          const t2 = w[right];
          if (t2.phonemes == null) {
            if ([...t2.text].every((c) => SUBTOKEN_JUNKS.has(c))) { t2.phonemes = ''; t2.rating = 3; }
            else if (this.fallback) { shouldFallback = true; break; }
          }
          left = 0;
        }
      }
      if (shouldFallback) {
        const tk = mergeTokens(w);
        const p = this.fallback(tk);
        w[0].phonemes = p ?? null; w[0].rating = 2;
        for (let j = 1; j < w.length; j++) { w[j].phonemes = ''; w[j].rating = 2; }
      } else resolveTokens(w);
    }
    const out = words.map((w) => (Array.isArray(w) ? mergeTokens(w, this.unk) : w));
    for (const tk of out) if (tk.phonemes) tk.phonemes = tk.phonemes.replaceAll('ɾ', 'T').replaceAll('ʔ', 't');
    return { phonemes: out.map((tk) => (tk.phonemes == null ? this.unk : tk.phonemes) + tk.whitespace).join(''), tokens: out };
  }
}
