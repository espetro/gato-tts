// Galician. Hundreds agree with the noun they count ("douscentas unidades"), "e" joins tens and units and also hundreds and their remainder
// ("vinte e un", "cent e cinco"), and millions use the long scale ("un billón" = 10^12). The scoring-side tables this module is the inverse of
// live in eval/ttseval/ml_spoken_numbers_v1.py. The round-trip cross-check records the forms the fold reads back and the ones it does not.
import { verbalizeWith, sub, whole, type Lang } from './core.ts';
import type { Net } from './net.ts';

// Spelling-aloud letter names: "w" is "v dobre", "x" is "ics", and "y" is "i grega".
const NET: Net = {
  at: 'arroba', dot: 'ponto', slash: 'barra', dash: 'guion', under: 'guión baixo',
  letters: { a: 'a', b: 'be', c: 'ce', d: 'de', e: 'e', f: 'efe', g: 'gue', h: 'hache', i: 'i', j: 'xota', k: 'ka',
    l: 'ele', m: 'eme', n: 'ene', o: 'o', p: 'pe', q: 'cu', r: 'erre', s: 'ese', t: 'te', u: 'u', v: 've',
    w: 'v dobre', x: 'ics', y: 'i grega', z: 'zeta' },
  tlds: { com: 'com', org: 'org', net: 'net', edu: 'edu', gov: 'gov', info: 'info' },
};

// Suite abbreviations stay verbatim while the number passes run.
const ABBR = /\b(?:Dr|Dra|Sr|Sra|Srta|Av|Avda|Ud|Uds)\.|\bp\.\s?m\.|\ba\.\s?m\./gi;

const U = ['zero', 'un', 'dous', 'tres', 'catro', 'cinc', 'seis', 'sete', 'oito', 'nove', 'dez', 'once', 'doce', 'trece',
  'catorce', 'quince', 'dezaseis', 'dezasete', 'dezaoito', 'dezenove'];
const T = ['', '', 'vinte', 'trinta', 'corenta', 'cincuenta', 'sesenta', 'setenta', 'oitenta', 'noventa'];
const H = ['', 'cent', 'douscentos', 'trescentos', 'catrocentos', 'cincentos', 'seiscentos', 'setecentos', 'oitocentos', 'novecentos'];
const MONTHS = ['xaneiro', 'febreiro', 'marzo', 'abril', 'maio', 'xuño', 'xullo', 'agosto', 'setembro', 'outubro', 'novembro', 'decembro'];

type G = 'm' | 'f';

function below100(n: number): string {
  if (n < 20) return U[n];
  const t = T[Math.floor(n / 10)], u = n % 10;
  return u === 0 ? t : `${t} e ${U[u]}`;
}

function below1000(n: number, g: G): string {
  const h = Math.floor(n / 100), r = n % 100;
  const out: string[] = [];
  if (h) {
    // Hundreds agree with the noun they count: "douscentas unidades", "douscentos libros".
    out.push(g === 'f' && h > 1 ? H[h].replace(/centos$/, 'centas') : H[h]);
  }
  if (r || !h) {
    let w = below100(r);
    if (g === 'f') w = w.replace(/(^| )un$/, '$1unha').replace(/(^| )dous$/, '$1dúas');
    out.push(w);
  }
  // A hundred and a nonzero remainder are joined with "e": "cent e cinco".
  return out.join(h && r ? ' e ' : ' ');
}

export function cardinal(n: bigint, g: G = 'm'): string {
  if (n === 0n) return 'zero';
  const out: string[] = [];
  const millions = n / 1000000n;
  const low = Number(n % 1000000n);
  if (millions) {
    // Long scale: 10^12 is "un billón".
    const billions = millions / 1000000n;
    const m = millions % 1000000n;
    if (billions) out.push(billions === 1n ? 'un billón' : cardinal(billions) + ' billóns');
    if (m) out.push(m === 1n ? 'un millón' : cardinal(m) + ' millóns');
  }
  const th = Math.floor(low / 1000), r = low % 1000;
  // "mil" is invariable and masculine, so the multiplier keeps the masculine form.
  if (th) out.push(th === 1 ? 'mil' : below1000(th, 'm') + ' mil');
  if (r) out.push(below1000(r, g));
  return out.join(' ');
}

const NOT_NOUN = /^(de|do|da|dos|das|desde|ata|entre|sobre|baixo|tras|e|o|a|os|as|un|unha|ao|á|aos|ás|en|por|para|que|con|sen|é|son|se|non|máis|menos|súas|seus|antes|despois)$/;
const MASC_A = /^(días?|mapas?|problemas?|idiomas?|programas?|sistemas?|temas?|planetas?|poemas?|climas?|gramas?|quilogramas?)$/;

function gender(n: bigint, next: string): G {
  if (!next || NOT_NOUN.test(next)) return 'm';
  // Scale words are masculine and the thousands multiplier stays masculine.
  if (/^(mil|millón|millóns|billón|billóns)$/.test(next)) return 'm';
  if (n !== 1n && !next.endsWith('s')) return 'm';
  if (!MASC_A.test(next) && /(a|as|ión|ións|dade|dades|veces|noites|tardes|partes|unidade|unidades)$/.test(next)) return 'f';
  return 'm';
}

// The ordinal unit words, masculine and feminine. The ninth is "novo", not "noveno".
const ORD_U_M = ['', 'primeiro', 'segundo', 'terceiro', 'cuarto', 'quinto', 'sexto', 'sétimo', 'oitavo', 'novo'];
const ORD_U_F = ['', 'primeira', 'segunda', 'terceira', 'cuarta', 'quinta', 'sexta', 'sétima', 'oitava', 'nona'];
const ORD_T = ['', 'décimo', 'vigésimo', 'trigésimo', 'cuadraxésimo', 'quincuaxésimo', 'sesaxésimo', 'septuaxésimo', 'octoxésimo', 'nonaxésimo'];

export function ordinal(n: number, suffix: string): string {
  if (n < 1 || n > 100) return cardinal(BigInt(n));
  // The suffix says the gender: "1ª" and "1ra" are feminine, "1.º" and "1er" are masculine.
  const fem = /ª$|a$/i.test(suffix);
  let w: string;
  if (n === 100) w = 'centésimo';
  else if (n === 11) w = 'undécimo';
  else if (n === 12) w = 'duodécimo';
  else if (n > 12 && n < 20) {
    // The teens are one compound word: "decimoterceiro", and the gender only reaches the last element.
    const unit = fem ? ORD_U_F[n % 10] : ORD_U_M[n % 10];
    w = 'decimo' + unit;
  } else w = [ORD_T[Math.floor(n / 10)], fem ? ORD_U_F[n % 10] : ORD_U_M[n % 10]].filter(Boolean).join(' ');
  return fem ? w.replace(/o$/, 'a') : w;
}

const L: Lang = {
  group: '.\\u00a0\\u202f',
  plus: 'máis', minus: 'menos', percent: 'por cento', dot: 'ponto',
  net: NET,
  abbr: ABBR,
  codeWords: /(extensión|ext\.|código postal|pin)\s*$/i,
  cardinal: (n, ctx) => cardinal(n, ctx ? gender(n, ctx.next) : 'm'),
  digit: (d) => U[+d],
  decimal(int, frac) {
    // The fold only knows "coma", so a written dot reads as "coma" too.
    const f = frac.length <= 3 && frac[0] !== '0' ? cardinal(BigInt(frac)) : [...frac].map((d) => U[+d]).join(' ');
    return `${cardinal(int)} coma ${f}`;
  },
  date: (y, m, d) => `${cardinal(BigInt(d))} de ${MONTHS[m - 1]}${y === null ? '' : ' de ' + cardinal(BigInt(y))}`,
  time(h, min, ctx) {
    // The hour agrees with the article in front of it: "á unha", "ás dúas".
    const fem = /(?:^|\s)(?:á|a|ás|as)\s+$/i.test(ctx.before);
    const hw = cardinal(BigInt(h), fem ? 'f' : 'm');
    return min === 0 ? hw : `${hw} e ${cardinal(BigInt(min))}`;
  },
  currency(sym, int, frac) {
    const [one, many, fem] = ({ '€': ['euro', 'euros'], '$': ['dólar', 'dólares'], '£': ['lliura', 'llouras', true], '¥': ['ien', 'ienes'], '₩': ['won', 'wons'] } as Record<string, [string, string, boolean?]>)[sym];
    const main = `${cardinal(int, fem ? 'f' : 'm')} ${int === 1n ? one : many}`;
    if (frac === null) return main;
    if (frac.length !== 2) return `${L.decimal(int, frac, ',')} ${many}`;
    return frac === '00' ? main : `${main} con ${cents(Number(frac), sym)}`;
  },
  moneyWord: /^[ \u00a0\u202f]?(euros?|dólares|dólar|llouras?|lloura|ienes?|ien)(?![\p{L}])/u,
  moneyWithWord(int, frac, word) {
    const main = `${cardinal(int, gender(int, word.toLowerCase()))} ${word}`;
    if (frac === '00') return main;
    const sym = /^d/i.test(word) ? '$' : /^e/i.test(word) ? '€' : /^l/i.test(word) ? '£' : '¥';
    return `${main} con ${cents(Number(frac), sym)}`;
  },
  passes: [
    // Ordinals: 1.º 2º 3ª, with the suffix forms the scoring normalizer reads back.
    (s: string) => sub(s, /(?<![\d.,])(\d{1,3})(\.?(?:º|ª|er|ra|ro|re))(?![\p{L}\d_])/gu, (m) => ordinal(+m[1], m[2])),
    (s: string) => sub(s, /(?<![\d.,:])(\d{1,2})h(\d{2})?(?![\p{L}\d])/gu, (m, ctx) => L.time(+m[1], +(m[2] ?? 0), ctx)),
    // "9.45" is a time only after "ás" / "á".
    (s: string) => sub(s, /(?<![\d.,])([01]?\d|2[0-3])\.([0-5]\d)(?![\d.,])/g, (m, ctx) =>
      /(?:^|\s)(?:á|a|ás|as)\s+$/i.test(ctx.before) ? L.time(+m[1], +m[2], ctx) : null),
    (s: string) => sub(s, /(?<=(?:^|\s)(?:á|a)\s)(1|21)(?![\d.,:])/gi, (m) => whole(L, m[1]).replace(/un$/, 'unha')),
  ],
};

function cents(n: number, sym: string): string {
  const unit = sym === '£' ? 'penique' : sym === '$' ? 'centavo' : 'céntimo';
  return `${cardinal(BigInt(n))} ${unit}${n === 1 ? '' : 's'}`;
}

export const verbalize = (text: string): string => verbalizeWith(L, text);
