// Catalan. Standard IEC (Institut d'Estudis Catalans) conventions: "cent" not
// "cient", hyphenated compound hundreds ("dos-cents"), "vint-i-un" for the
// 21..29 range, "trenta-u" for 31..39, and the "u" apocope before a masculine
// singular noun. See docs/normalization-v5-ca-gl-pl.md for the scoring-side
// tables that this module is the inverse of.
import { verbalizeWith, sub, whole, type Lang } from './core.ts';
import type { Net } from './net.ts';

// Spelling-aloud letter names, as the IEC gives them: "w" is "v doble",
// "x" is "ics", "y" is "i grega".
const NET: Net = {
  at: 'arrova', dot: 'punt', slash: 'barra', dash: 'guionet', under: 'guió baix',
  letters: { a: 'a', b: 'be', c: 'ce', d: 'de', e: 'e', f: 'efa', g: 'ge', h: 'hac', i: 'i', j: 'jota', k: 'ka',
    l: 'ela', m: 'ema', n: 'ena', o: 'o', p: 'pe', q: 'cu', r: 'erra', s: 'essa', t: 'te', u: 'u', v: 've',
    w: 've doble', x: 'ics', y: 'i grega', z: 'zeta' },
  tlds: { com: 'com', org: 'org', net: 'net', edu: 'edu', gov: 'gov', info: 'info' },
};

// Suite abbreviations stay verbatim ("Dr.", "Dra.", "Av.", "p. m.").
const ABBR = /\b(?:Dr|Dra|Sr|Sra|Srta|Av|Avda|Ud|Uds)\.|\bp\.\s?m\.|\ba\.\s?m\./gi;

const U = ['zero', 'u', 'dos', 'tres', 'quatre', 'cinc', 'sis', 'set', 'vuit', 'nou', 'deu', 'onze', 'dotze', 'tretze',
  'catorze', 'quinze', 'setze', 'disset', 'divuit', 'dinou'];
const T = ['', '', 'vint', 'trenta', 'quaranta', 'cinquanta', 'seixanta', 'setanta', 'vuitanta', 'noranta'];
const H = ['', 'cent', 'dos-cents', 'tres-cents', 'quatre-cents', 'cinc-cents', 'sis-cents', 'set-cents', 'vuit-cents', 'nou-cents'];
const MONTHS = ['gener', 'febrer', 'març', 'abril', 'maig', 'juny', 'juliol', 'agost', 'setembre', 'octubre', 'novembre', 'desembre'];

/** 'm' = plain counting (u), 'ap' = before a masculine noun (un), 'f' = feminine (una/dones). */
type G = 'm' | 'ap' | 'f';

function below100(n: number): string {
  if (n < 20) return U[n];
  const t = T[Math.floor(n / 10)], u = n % 10;
  if (n < 30) return u === 0 ? 'vint' : `vint-i-${U[u]}`;
  return u === 0 ? t : `${t}-${U[u]}`;
}

function below1000(n: number, g: G): string {
  const h = Math.floor(n / 100), r = n % 100;
  const out: string[] = [];
  if (h) {
    // "dos-cents" is masculine; before a feminine noun it becomes "dos-centes".
    let w = H[h];
    if (g === 'f' && h > 1) w = w.replace(/cents$/, 'centes');
    out.push(w);
  }
  if (r || !h) {
    let w = below100(r);
    // The unit is apocopated before a noun: "un lloc", not "u lloc".
    if (g === 'ap') w = w.replace(/(^|-)u$/, '$1un');
    else if (g === 'f') w = w.replace(/(^|-)u$/, '$1una');
    out.push(w);
  }
  return out.join(' ');
}

export function cardinal(n: bigint, g: G = 'm'): string {
  if (n === 0n) return 'zero';
  const out: string[] = [];
  const millions = n / 1000000n;
  const low = Number(n % 1000000n);
  if (millions) {
    // Long scale: 10^12 is "un bilió".
    const billions = millions / 1000000n;
    const m = millions % 1000000n;
    if (billions) out.push(billions === 1n ? 'un bilió' : cardinal(billions, 'ap') + ' bilions');
    if (m) out.push(m === 1n ? 'un milió' : cardinal(m, 'ap') + ' milions');
  }
  const th = Math.floor(low / 1000), r = low % 1000;
  if (th) {
    // "mil" takes the apocope form of the multiplier ("vint-i-un mil"), but the
    // hundreds stay masculine ("dos-cents mil", never "dos-centes mil").
    out.push(th === 1 ? 'mil' : below1000(th, 'ap') + ' mil');
  }
  if (r) out.push(below1000(r, g));
  return out.join(' ');
}

const NOT_NOUN = /^(de|del|i|o|u|a|al|en|per|que|amb|sense|és|són|se|no|més|menys|les|els|seus|abans|després)$/;
const MASC_A = /^(dies?|mapes?|problemes?|idiomes?|programes?|sistemes?|temes?|planetes?|poemes?|climes?|grams?|quilograms?)$/;

function gender(n: bigint, next: string): G {
  if (!next || NOT_NOUN.test(next)) return 'm';
  // "mil" is an invariable scale word: "trenta-u mil", not "trenta-un mil".
  if (next === 'mil') return 'm';
  // "milió" and "milions" are nouns and take the apocope: "un milió".
  if (/^(milió|milions)$/.test(next)) return 'ap';
  if (n !== 1n && !next.endsWith('s')) return 'm';
  if (!MASC_A.test(next) && /(a|es|ció|cions|tat|tats|vegades|nits|tardes|parts)$/.test(next)) return 'f';
  return 'ap';
}

const ORD_U = ['', 'primer', 'segon', 'tercer', 'quart', 'cinquè', 'sisè', 'setè', 'vuitè', 'novè'];
const ORD_T = ['', 'desè', 'vintè', 'trentaè', 'quarantaè', 'cinquantaè', 'seixantaè', 'setantaè', 'vuitantaè', 'norantaè'];

export function ordinal(n: number, suffix: string): string {
  if (n < 1 || n > 100) return cardinal(BigInt(n));
  let w: string;
  if (n === 100) w = 'centè';
  else if (n === 11) w = 'onzè';
  else if (n === 12) w = 'dotzè';
  else w = [ORD_T[Math.floor(n / 10)], ORD_U[n % 10]].filter(Boolean).join(' ');
  // The abbreviation says the gender: "1r" is masculine, "1ra" feminine.
  // A trailing "a" marks the feminine forms (ra, na, ta, era, ona).
  const fem = /a$/.test(suffix);
  const plural = /s$/.test(suffix);
  if (fem) {
    if (w === 'primer' || w === 'tercer') w += 'a';
    else if (w.endsWith('è')) w = w.replace(/è$/, 'ena');
    else if (w.endsWith('on')) w = w.replace(/on$/, 'ona');
    else if (w.endsWith('t')) w += 'a';
    else if (w.endsWith('r')) w += 'a';
  }
  return plural ? w + 's' : w;
}

const L: Lang = {
  group: '.\\u00a0\\u202f',
  plus: 'més', minus: 'menys', percent: 'per cent', dot: 'punt',
  net: NET,
  abbr: ABBR,
  codeWords: /(extensió|ext\.|codi postal|pin)\s*$/i,
  cardinal: (n, ctx) => cardinal(n, ctx ? gender(n, ctx.next) : 'm'),
  digit: (d) => U[+d],
  decimal(int, frac, sep) {
    const f = frac.length <= 3 && frac[0] !== '0' ? cardinal(BigInt(frac)) : [...frac].map((d) => U[+d]).join(' ');
    return `${cardinal(int)} ${sep === '.' ? 'punt' : 'coma'} ${f}`;
  },
  date: (y, m, d) => `${cardinal(BigInt(d))} de ${MONTHS[m - 1]}${y === null ? '' : ' de ' + cardinal(BigInt(y))}`,
  time(h, min, ctx) {
    // "les dues" / "la una" both trigger the feminine hour form.
    const fem = /\ble?s?\s*$/i.test(ctx.before) || /\bla\s*$/i.test(ctx.before);
    const hw = cardinal(BigInt(h), fem ? 'f' : 'm');
    return min === 0 ? hw : `${hw} i ${cardinal(BigInt(min))}`;
  },
  currency(sym, int, frac) {
    const [one, many, fem] = ({ '€': ['euro', 'euros'], '$': ['dòlar', 'dòlars'], '£': ['lliura', 'lliures', true], '¥': ['ien', 'iens'], '₩': ['won', 'wons'] } as Record<string, [string, string, boolean?]>)[sym];
    const main = `${cardinal(int, fem ? 'f' : 'ap')} ${int === 1n ? one : many}`;
    if (frac === null) return main;
    if (frac.length !== 2) return `${L.decimal(int, frac, ',')} ${many}`;
    return frac === '00' ? main : `${main} amb ${cents(Number(frac), sym)}`;
  },
  moneyWord: /^[ \u00a0\u202f]?(euros?|dòlars|dòlar|lliures|lliura)(?![\p{L}])/u,
  moneyWithWord(int, frac, word) {
    const main = `${cardinal(int, gender(int, word.toLowerCase()))} ${word}`;
    if (frac === '00') return main;
    return `${main} amb ${cents(Number(frac), /^d/i.test(word) ? '$' : /^e/i.test(word) ? '€' : '')}`;
  },
  passes: [
    // ordinals: 1r 2n 3r 4t 1ra 2na 3ra 4ta 1er 2on 3er 4rt
    (s: string) => sub(s, /(?<![\d.,])(\d{1,3})(rta|nta|era|ona|rt|nt|ra|na|ta|er|on|r|n|t)(?![\p{L}\d])/gu, (m) => ordinal(+m[1], m[2])),
    (s: string) => sub(s, /(?<![\d.,:])(\d{1,2})h(\d{2})?(?![\p{L}\d])/gu, (m, ctx) => L.time(+m[1], +(m[2] ?? 0), ctx)),
    // "9.45" read as a time only after "a les" / "a la"
    (s: string) => sub(s, /(?<![\d.,])([01]?\d|2[0-3])\.([0-5]\d)(?![\d.,])/g, (m, ctx) =>
      /\bles?\s*$/i.test(ctx.before) ? L.time(+m[1], +m[2], ctx) : null),
    // "la una" / "les una" take the feminine article
    (s: string) => sub(s, /(?<=\ble(?:s)? )(1|21)(?![\d.,:])/gi, (m) => whole(L, m[1]).replace(/u$/, 'una')),
  ],
};

function cents(n: number, sym: string): string {
  const unit = sym === '€' ? 'cèntim' : sym === '£' ? 'penic' : 'cèntim';
  return `${cardinal(BigInt(n), 'ap')} ${unit}${n === 1 ? '' : 's'}`;
}

export const verbalize = (text: string): string => verbalizeWith(L, text);
