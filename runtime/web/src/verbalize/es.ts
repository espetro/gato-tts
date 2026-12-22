// Spanish. Written convention of the MLS audiobooks: "veintiún", "doscientas", "y" only between tens and units.
import { verbalizeWith, sub, whole, type Lang } from './core.ts';
import type { Net } from './net.ts';

// Spelling-aloud letter names (RAE convention: "www" -> "uve doble uve doble uve doble").
const NET: Net = {
  at: 'arroba', dot: 'punto', slash: 'barra', dash: 'guion', under: 'guión bajo',
  letters: { a: 'a', b: 'be', c: 'ce', d: 'de', e: 'e', f: 'efe', g: 'ge', h: 'hache', i: 'i', j: 'jota', k: 'ka',
    l: 'ele', m: 'eme', n: 'ene', o: 'o', p: 'pe', q: 'cu', r: 'ere', s: 'ese', t: 'te', u: 'u', v: 've',
    w: 'uve doble', x: 'equis', y: 'i griega', z: 'zeta' },
  tlds: { com: 'com', org: 'org', net: 'net', edu: 'edu', gov: 'gov', info: 'info' },
};

// Suite abbreviations stay verbatim ("Dr.", "Av.", "p. m."); they are masked while numbers are spoken.
const ABBR = /\b(?:Dr|Dra|Sr|Sra|Sres|Sras|Dn|Dña|Av|Avda|Sta)\.|\bp\.\s?m\.|\ba\.\s?m\./gi;

const U = ['cero', 'uno', 'dos', 'tres', 'cuatro', 'cinco', 'seis', 'siete', 'ocho', 'nueve', 'diez', 'once', 'doce', 'trece',
  'catorce', 'quince', 'dieciséis', 'diecisiete', 'dieciocho', 'diecinueve', 'veinte', 'veintiuno', 'veintidós', 'veintitrés',
  'veinticuatro', 'veinticinco', 'veintiséis', 'veintisiete', 'veintiocho', 'veintinueve'];
const T = ['', '', '', 'treinta', 'cuarenta', 'cincuenta', 'sesenta', 'setenta', 'ochenta', 'noventa'];
const H = ['', 'ciento', 'doscientos', 'trescientos', 'cuatrocientos', 'quinientos', 'seiscientos', 'setecientos', 'ochocientos', 'novecientos'];
const MONTHS = ['enero', 'febrero', 'marzo', 'abril', 'mayo', 'junio', 'julio', 'agosto', 'septiembre', 'octubre', 'noviembre', 'diciembre'];

/** 'm' = plain counting form (uno), 'ap' = before a masculine noun (un), 'f' = before a feminine noun */
type G = 'm' | 'ap' | 'f';

function below1000(n: number, g: G): string {
  if (n === 100) return 'cien';
  const h = Math.floor(n / 100), r = n % 100;
  const out: string[] = [];
  if (h) out.push(g === 'f' && h > 1 ? H[h].replace(/os$/, 'as') : H[h]);
  if (r || !h) {
    let w = r < 30 ? U[r] : T[Math.floor(r / 10)] + (r % 10 ? ' y ' + U[r % 10] : '');
    if (r % 10 === 1 && r !== 11) {
      if (g === 'ap') w = w.replace(/veintiuno$/, 'veintiún').replace(/uno$/, 'un');
      else if (g === 'f') w = w.replace(/uno$/, 'una');
    }
    out.push(w);
  }
  return out.join(' ');
}

export function cardinal(n: bigint, g: G = 'm'): string {
  if (n === 0n) return 'cero';
  const out: string[] = [];
  const millions = n / 1000000n;
  const low = Number(n % 1000000n);
  if (millions) {
    // long scale: 10^12 is "un billón"
    const billions = millions / 1000000n;
    const m = millions % 1000000n;
    if (billions) out.push(billions === 1n ? 'un billón' : cardinal(billions, 'ap') + ' billones');
    if (m) out.push(m === 1n ? 'un millón' : cardinal(m, 'ap') + ' millones');
  }
  const th = Math.floor(low / 1000), r = low % 1000;
  if (th) out.push(th === 1 ? 'mil' : below1000(th, g === 'f' ? 'f' : 'ap') + ' mil');
  if (r) out.push(below1000(r, g));
  return out.join(' ');
}

const NOT_NOUN = /^(de|del|y|o|u|a|al|en|por|para|que|con|sin|es|son|se|no|más|menos|las|los|sus|antes|después)$/;
const MASC_A = /^(días?|mapas?|problemas?|idiomas?|programas?|sistemas?|temas?|planetas?|poemas?|climas?|gramas?|kilogramas?)$/;

function gender(n: bigint, next: string): G {
  if (!next || NOT_NOUN.test(next)) return 'm';
  if (/^(mil|millón|millones)$/.test(next)) return 'ap';
  if (n !== 1n && !next.endsWith('s')) return 'm';
  if (!MASC_A.test(next) && /(a|as|ión|iones|dad|dades|veces|noches|tardes|partes)$/.test(next)) return 'f';
  return 'ap';
}

const ORD_U = ['', 'primero', 'segundo', 'tercero', 'cuarto', 'quinto', 'sexto', 'séptimo', 'octavo', 'noveno'];
const ORD_T = ['', 'décimo', 'vigésimo', 'trigésimo', 'cuadragésimo', 'quincuagésimo', 'sexagésimo', 'septuagésimo', 'octogésimo', 'nonagésimo'];

export function ordinal(n: number, suffix: string): string {
  if (n < 1 || n > 100) return cardinal(BigInt(n));
  let w: string;
  if (n === 100) w = 'centésimo';
  else if (n === 11) w = 'undécimo';
  else if (n === 12) w = 'duodécimo';
  else w = [ORD_T[Math.floor(n / 10)], ORD_U[n % 10]].filter(Boolean).join(' ');
  if (/^\.?(er)$/i.test(suffix)) return w.replace(/(primer|tercer)o$/, '$1');
  const fem = /ª|a/i.test(suffix);
  const plural = /s$/i.test(suffix);
  if (fem) w = w.replace(/o\b/g, 'a');
  return plural ? w.replace(/(\S)$/, '$1s') : w;
}

const L: Lang = {
  group: '.\\u00a0\\u202f',
  plus: 'más', minus: 'menos', percent: 'por ciento', dot: 'punto',
  net: NET,
  abbr: ABBR,
  codeWords: /(extensión|ext\.|código postal|pin)\s*$/i,
  cardinal: (n, ctx) => cardinal(n, ctx ? gender(n, ctx.next) : 'm'),
  digit: (d) => U[+d],
  decimal(int, frac, sep) {
    const f = frac.length <= 3 && frac[0] !== '0' ? cardinal(BigInt(frac)) : [...frac].map((d) => U[+d]).join(' ');
    return `${cardinal(int)} ${sep === '.' ? 'punto' : 'coma'} ${f}`;
  },
  date: (y, m, d) => `${cardinal(BigInt(d))} de ${MONTHS[m - 1]}${y === null ? '' : ' de ' + cardinal(BigInt(y))}`,
  time(h, min, ctx) {
    const fem = /\blas?\s*$/i.test(ctx.before);
    const hw = cardinal(BigInt(h), fem ? 'f' : 'm');
    return min === 0 ? hw : `${hw} y ${cardinal(BigInt(min))}`;
  },
  currency(sym, int, frac) {
    const [one, many, fem] = ({ '€': ['euro', 'euros'], '$': ['dólar', 'dólares'], '£': ['libra', 'libras', true], '¥': ['yen', 'yenes'], '₩': ['won', 'wones'] } as Record<string, [string, string, boolean?]>)[sym];
    const main = `${cardinal(int, fem ? 'f' : 'ap')} ${int === 1n ? one : many}`;
    if (frac === null) return main;
    if (frac.length !== 2) return `${L.decimal(int, frac, ',')} ${many}`;
    return frac === '00' ? main : `${main} con ${cents(Number(frac), sym)}`;
  },
  moneyWord: /^[ \u00a0\u202f]?(euros?|dólares|dólar|libras?|pesos?)(?![\p{L}])/u,
  moneyWithWord(int, frac, word) {
    const main = `${cardinal(int, gender(int, word.toLowerCase()))} ${word}`;
    if (frac === '00') return main;
    return `${main} con ${cents(Number(frac), /^d/i.test(word) ? '$' : /^e/i.test(word) ? '€' : '')}`;
  },
  passes: [
    // ordinals: 1.er 2.º 3.ª 1.o 21.º
    (s: string) => sub(s, /(?<![\d.,])(\d{1,3})(\.?(?:er|º|ª|°)s?|\.(?:os|as|o|a))(?![\p{L}\d])/gu, (m) => ordinal(+m[1], m[2])),
    (s: string) => sub(s, /(?<![\d.,:])(\d{1,2})h(\d{2})?(?![\p{L}\d])/gu, (m, ctx) => L.time(+m[1], +(m[2] ?? 0), ctx)),
    // "9.45" read as a time only after "a las" / "a la"
    (s: string) => sub(s, /(?<![\d.,])([01]?\d|2[0-3])\.([0-5]\d)(?![\d.,])/g, (m, ctx) =>
      /\blas?\s*$/i.test(ctx.before) ? L.time(+m[1], +m[2], ctx) : null),
    (s: string) => sub(s, /(?<=\bla(?:s)? )(1|21)(?![\d.,:])/gi, (m) => whole(L, m[1]).replace(/uno$/, 'una')),
  ],
};

function cents(n: number, sym: string): string {
  const unit = sym === '€' ? 'céntimo' : sym === '£' ? 'penique' : 'centavo';
  return `${cardinal(BigInt(n), 'ap')} ${unit}${n === 1 ? '' : 's'}`;
}

export const verbalize = (text: string): string => verbalizeWith(L, text);
