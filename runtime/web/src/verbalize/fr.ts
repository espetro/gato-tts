// French, France convention, traditional hyphenation ("mille deux cent quarante-sept"), as in the MLS books.
import { verbalizeWith, sub, type Lang } from './core.ts';
import type { Net } from './net.ts';

// Spelling-aloud letter names; "w" is "double vé", "y" is "i grec".
const NET: Net = {
  at: 'arobase', dot: 'point', slash: 'slash', dash: 'tiret', under: 'tiret du bas',
  letters: { a: 'a', b: 'bé', c: 'cé', d: 'dé', e: 'e', f: 'èf', g: 'gé', h: 'hache', i: 'i', j: 'ji', k: 'ka',
    l: 'el', m: 'èm', n: 'èn', o: 'o', p: 'pé', q: 'cu', r: 'èr', s: 'ès', t: 'té', u: 'u', v: 'vé',
    w: 'double vé', x: 'iks', y: 'i grec', z: 'zède' },
  tlds: { com: 'com', org: 'org', net: 'net', edu: 'edu', gov: 'gov', info: 'info' },
};

// Suite abbreviations stay verbatim ("Dr", "Pr", "av."); masked while numbers are spoken.
const ABBR = /\b(?:Dr|Pr|M|Mme|Mlle|MM)\b|\b(?:av|etc)\./gi;

const U = ['zéro', 'un', 'deux', 'trois', 'quatre', 'cinq', 'six', 'sept', 'huit', 'neuf', 'dix', 'onze', 'douze', 'treize',
  'quatorze', 'quinze', 'seize', 'dix-sept', 'dix-huit', 'dix-neuf'];
const T = ['', '', 'vingt', 'trente', 'quarante', 'cinquante', 'soixante'];
const MONTHS = ['janvier', 'février', 'mars', 'avril', 'mai', 'juin', 'juillet', 'août', 'septembre', 'octobre', 'novembre', 'décembre'];

function below100(n: number): string {
  if (n < 20) return U[n];
  if (n < 70) {
    const t = T[Math.floor(n / 10)], u = n % 10;
    return u === 0 ? t : u === 1 ? `${t} et un` : `${t}-${U[u]}`;
  }
  if (n < 80) return n === 71 ? 'soixante et onze' : `soixante-${U[n - 60]}`;
  return n === 80 ? 'quatre-vingts' : `quatre-vingt-${U[n - 80]}`;
}

function below1000(n: number): string {
  const h = Math.floor(n / 100), r = n % 100;
  if (!h) return below100(r);
  const head = h === 1 ? 'cent' : `${U[h]} cent${r ? '' : 's'}`;
  return r ? `${head} ${below100(r)}` : head;
}

export function cardinal(n: bigint, fem = false): string {
  if (n === 0n) return 'zéro';
  const out: string[] = [];
  let rest = n;
  for (const [unit, name] of [[1000000000000n, 'billion'], [1000000000n, 'milliard'], [1000000n, 'million']] as const) {
    const q = rest / unit;
    if (q) out.push(`${cardinal(q)} ${name}${q > 1n ? 's' : ''}`);
    rest %= unit;
  }
  const th = Number(rest / 1000n), r = Number(rest % 1000n);
  // "quatre-vingt mille", "deux cent mille": no plural s before mille
  if (th) out.push(th === 1 ? 'mille' : below1000(th).replace(/(vingt|cent)s$/, '$1') + ' mille');
  if (r) out.push(below1000(r));
  const words = out.join(' ');
  return fem ? words.replace(/\bun$/, 'une') : words;
}

const FEM = /^(heures?|pages?|personnes?|fois|minutes?|secondes?|années?|semaines?|journées?|nuits?|livres? sterling|voitures?|femmes?|filles?|villes?|maisons?|.*tions?)$/;

export function ordinal(n: number, suffix = 'e'): string {
  const plural = /s$/.test(suffix) ? 's' : '';
  const sfx = suffix.replace(/s$/, '');
  if (n === 1) return (/^(re|ère)$/.test(sfx) ? 'première' : 'premier') + plural;
  if (n === 2 && /^n?d/.test(sfx)) return (sfx === 'nde' || sfx === 'de' ? 'seconde' : 'second') + plural;
  let w = cardinal(BigInt(n)).replace(/(vingt|cent|million|milliard)s$/, '$1');
  if (w.endsWith('cinq')) w += 'u';
  else if (w.endsWith('neuf')) w = w.slice(0, -1) + 'v';
  else if (w.endsWith('e')) w = w.slice(0, -1);
  return w + 'ième' + plural;
}

function time(h: number, min: number): string {
  const head = `${cardinal(BigInt(h), true)} heure${h > 1 ? 's' : ''}`;
  return min ? `${head} ${cardinal(BigInt(min), true)}` : head;
}

const day = (d: number) => (d === 1 ? 'premier' : cardinal(BigInt(d)));

const L: Lang = {
  group: ' .\\u00a0\\u202f',
  plus: 'plus', minus: 'moins', percent: 'pour cent', dot: 'point',
  net: NET,
  abbr: ABBR,
  codeWords: /(poste|extension|code postal|pin)\s*$/i,
  cardinal: (n, ctx) => cardinal(n, !!ctx && FEM.test(ctx.next)),
  digit: (d) => U[+d],
  decimal(int, frac, sep) {
    const f = frac.length <= 3 && frac[0] !== '0' ? cardinal(BigInt(frac)) : [...frac].map((d) => U[+d]).join(' ');
    return `${cardinal(int)} ${sep === '.' ? 'point' : 'virgule'} ${f}`;
  },
  date: (y, m, d) => `${day(d)} ${MONTHS[m - 1]}${y === null ? '' : ' ' + cardinal(BigInt(y))}`,
  time: (h, min) => time(h, min),
  currency(sym, int, frac) {
    const [one, many] = ({ '€': ['euro', 'euros'], '$': ['dollar', 'dollars'], '£': ['livre', 'livres'], '¥': ['yen', 'yens'], '₩': ['won', 'wons'] } as Record<string, [string, string]>)[sym];
    if (frac !== null && frac.length !== 2) return `${L.decimal(int, frac, ',')} ${many}`;
    const main = `${cardinal(int, sym === '£')} ${int < 2n ? one : many}`;
    return frac === null || frac === '00' ? main : `${main} ${cardinal(BigInt(frac))}`;
  },
  moneyWord: /^[ \u00a0\u202f]?(euros?|dollars?|livres?|francs?)(?![\p{L}])/u,
  moneyWithWord(int, frac, word) {
    const main = `${cardinal(int, /^livres?$/i.test(word))} ${word}`;
    return frac === '00' ? main : `${main} ${cardinal(BigInt(frac))}`;
  },
  passes: [
    (s: string) => sub(s, /(?<![\d.,])(\d{1,4})(ers?|res?|ères?|ndes?|nds?|des?|èmes?|ièmes?|es?|è)(?![\p{L}\d])/gu, (m) => ordinal(+m[1], m[2])),
    (s: string) => sub(s, new RegExp(`(?<![\\d.,])1(?= (?:${MONTHS.join('|')})(?![\\p{L}]))`, 'giu'), () => 'premier'),
    // "9 h 45", "17 h", "9h45", "9 heures 45"
    (s: string) => sub(s, /(?<![\d.,])([01]?\d|2[0-3])[ \u00a0\u202f]?(?:h|heures?)(?:[ \u00a0\u202f]?([0-5]\d))?(?![\p{L}\d])/gu, (m) => time(+m[1], +(m[2] ?? 0))),
    (s: string) => sub(s, /(?<![\d.,:])([01]?\d|2[0-3]):([0-5]\d)(?![\d:])/g, (m) => time(+m[1], +m[2])),
  ],
};

export const verbalize = (text: string): string => verbalizeWith(L, text);
