// Polish. Nominative cardinal forms, as the scoring-side fold in eval/ttseval/ml_spoken_numbers_v1.py reads them back.
// Tens and units join with a bare space ("dwadzieścia jeden" = 21), with no conjunction. The scale words inflect:
// "tysiąc"/"tysiące"/"tysięcy" and "milion"/"miliony"/"milionów". See docs/normalization-v5-ca-gl-pl.md for the rules
// the normalizer folds.
import { verbalizeWith, sub, type Lang } from './core.ts';
import type { Net } from './net.ts';

// Spelling-aloud letter names. "q" is "ku", "v" is "fau", "x" is "iks", "y" is "igrek".
const NET: Net = {
  at: 'małpa', dot: 'kropka', slash: 'ukośnik', dash: 'myślnik', under: 'podkreślenie',
  letters: { a: 'a', b: 'be', c: 'ce', d: 'de', e: 'e', f: 'ef', g: 'gie', h: 'ha', i: 'i', j: 'jot', k: 'ka',
    l: 'el', m: 'em', n: 'en', o: 'o', p: 'pe', q: 'ku', r: 'er', s: 'es', t: 'te', u: 'u', v: 'fau',
    w: 'wu', x: 'iks', y: 'igrek', z: 'zet' },
  tlds: { com: 'com', org: 'org', net: 'net', edu: 'edu', gov: 'gov', info: 'info' },
};

// Suite abbreviations stay verbatim, like in the other languages. They are masked while the numbers are spoken, so the
// full stop of "Dr." can never be read as an ordinal suffix. The scoring side expands the same words in its word map,
// so both sides read "dr" as "doktor" and "ul" as "ulica".
const ABBR = /\b(?:Dr|Dra|Prof|Mgr|ul|nr|ew|zł|ok)\./gi;

const U = ['zero', 'jeden', 'dwa', 'trzy', 'cztery', 'pięć', 'sześć', 'siedem', 'osiem', 'dziewięć', 'dziesięć',
  'jedenaście', 'dwanaście', 'trzynaście', 'czternaście', 'piętnaście', 'szesnaście', 'siedemnaście', 'osiemnaście',
  'dziewiętnaście'];
const T = ['', '', 'dwadzieścia', 'trzydzieści', 'czterdzieści', 'pięćdziesiąt', 'sześćdziesiąt', 'siedemdziesiąt',
  'osiemdziesiąt', 'dziewięćdziesiąt'];
const H = ['', 'sto', 'dwieście', 'trzysta', 'czterysta', 'pięćset', 'sześćset', 'siedemset', 'osiemset', 'dziewięćset'];
// Dates take the genitive month name: "3 marca".
const MONTHS = ['stycznia', 'lutego', 'marca', 'kwietnia', 'maja', 'czerwca', 'lipca', 'sierpnia', 'września',
  'października', 'listopada', 'grudnia'];

function below1000(n: number): string {
  const h = Math.floor(n / 100), r = n % 100;
  const out: string[] = [];
  if (h) out.push(H[h]);
  if (r || !h) out.push(r < 20 ? U[r] : T[Math.floor(r / 10)] + (r % 10 ? ' ' + U[r % 10] : ''));
  return out.join(' ');
}

/** A multiplier ending in 2, 3 or 4 (but not 12, 13, 14) takes the paucal: "dwa tysiące", "trzy miliony". */
function paucal(n: number): boolean {
  return n % 100 >= 12 && n % 100 <= 14 ? false : n % 10 >= 2 && n % 10 <= 4;
}

export function cardinal(n: bigint): string {
  if (n === 0n) return 'zero';
  const out: string[] = [];
  const millions = n / 1000000n;
  const low = Number(n % 1000000n);
  if (millions) {
    // Long scale: 10^9 is "miliard". "millions" is counted in millions, so 1000 of them make one miliard.
    const billions = millions / 1000n;
    const m = Number(millions % 1000n);
    if (billions) out.push(billions === 1n ? 'miliard' : `${below1000(Number(billions))} ${paucal(Number(billions)) ? 'miliardy' : 'miliardów'}`);
    if (m) out.push(m === 1 ? 'milion' : `${below1000(m)} ${paucal(m) ? 'miliony' : 'milionów'}`);
  }
  const th = Math.floor(low / 1000), r = low % 1000;
  if (th) out.push(th === 1 ? 'tysiąc' : `${below1000(th)} ${paucal(th) ? 'tysiące' : 'tysięcy'}`);
  if (r) out.push(below1000(r));
  return out.join(' ');
}

// Nominative ordinals, one column per gender. The fold reads 1..10 and 20, the normalizer also 11..19.
const ORD_M = ['', 'pierwszy', 'drugi', 'trzeci', 'czwarty', 'piąty', 'szósty', 'siódmy', 'ósmy', 'dziewiąty', 'dziesiąty',
  'jedenasty', 'dwunasty', 'trzynasty', 'czternasty', 'piętnasty', 'szesnasty', 'siedemnasty', 'osiemnasty',
  'dziewiętnasty', 'dwudziesty'];
const ORD_F = ['', 'pierwsza', 'druga', 'trzecia', 'czwarta', 'piąta', 'szósta', 'siódma', 'ósma', 'dziewiąta', 'dziesiąta',
  'jedenasta', 'dwunasta', 'trzynasta', 'czternasta', 'piętnasta', 'szesnasta', 'siedemnasta', 'osiemnasta',
  'dziewiętnasta', 'dwudziesta'];
const ORD_N = ['', 'pierwsze', 'drugie', 'trzecie', 'czwarte', 'piąte', 'szóste', 'siódme', 'ósme', 'dziewiąte', 'dziesiąte',
  'jedenaste', 'dwunaste', 'trzynaste', 'czternaste', 'piętnaste', 'szesnaste', 'siedemnaste', 'osiemnaste',
  'dziewiętnaste', 'dwudzieste'];
// The nouns the scoring side's ordinal-digit pattern allows, with the gender each one takes.
const ORD_NOUN: Record<string, 'm' | 'f' | 'n'> = {
  miejsce: 'n', miejscu: 'n', miejsca: 'n', raz: 'm', razu: 'm', piętro: 'n', piętrze: 'n',
  klasa: 'f', klasie: 'f', część: 'f', części: 'f', stulecie: 'n', wieku: 'm', wojna: 'f', wojny: 'f',
};
const ORD_NOUN_RE = Object.keys(ORD_NOUN).join('|');
const MONTH_RE = MONTHS.join('|');

/** "1. miejsce", "3. marca". The dot marks an ordinal only before a noun that asks for one, as the fold reads it. */
function ordinal(n: number, after: string): string | null {
  // The word boundary is a lookahead, not "\b": JavaScript's "\b" is ASCII only, so it never matches after "część".
  if (new RegExp(`^[ \\u00a0\\u202f]*(?:${MONTH_RE})(?![\\p{L}\\p{M}])`, 'u').test(after)) {
    // A month is masculine, and the fold reads the nominative form: "trzeci marca".
    return n >= 1 && n < ORD_M.length ? ORD_M[n] : cardinal(BigInt(n));
  }
  const noun = new RegExp(`^[ \\u00a0\\u202f]*(${ORD_NOUN_RE})(?![\\p{L}\\p{M}])`, 'u').exec(after);
  if (!noun) return null;
  if (n < 1 || n >= ORD_M.length) return cardinal(BigInt(n));
  const g = ORD_NOUN[noun[1]];
  return g === 'f' ? ORD_F[n] : g === 'n' ? ORD_N[n] : ORD_M[n];
}

const L: Lang = {
  // Polish groups with a space, but the scoring side also accepts a dot, so a dot groups here as well.
  group: ' \\u00a0\\u202f.',
  plus: 'plus', minus: 'minus', percent: 'procent', dot: 'kropka',
  net: NET,
  abbr: ABBR,
  // The only word the scoring side cues a digit run on is "wewnętrzny" (a direct dial). "numer 4407" is not a cue,
  // so that number is read as a whole number, which is how the reference side keeps it.
  codeWords: /(wewnętrzny)\s*$/i,
  // A phone is read group by group, but the groups are separated by a space, not a comma: the fold joins the digits
  // after the "plus" cue only while they stay in one run.
  codeGroupSep: ' ',
  cardinal: (n) => cardinal(n),
  digit: (d) => U[+d],
  decimal(int, frac, sep) {
    // The fold only knows "przecinek", so a written dot reads as "przecinek" too; the URL path keeps "kropka".
    const f = frac.length <= 3 && frac[0] !== '0' ? cardinal(BigInt(frac)) : [...frac].map((d) => U[+d]).join(' ');
    return `${cardinal(int)} przecinek ${f}`;
  },
  // "3 marca 2027 roku": the day and the year are plain cardinals, the way the normalizer reads them back.
  date: (y, m, d) => `${cardinal(BigInt(d))} ${MONTHS[m - 1]}${y === null ? '' : ' ' + cardinal(BigInt(y))}`,
  // The scoring side reads "9 45" back as the written 9:45, so hours and minutes stay bare cardinals.
  time: (h, min) => (min === 0 ? cardinal(BigInt(h)) : `${cardinal(BigInt(h))} ${cardinal(BigInt(min))}`),
  currency(sym, int, frac) {
    // "euro" is invariable; the others take the singular for one and the plural otherwise, as the word map gives them.
    const [one, many] = ({ '€': ['euro', 'euro'], '$': ['dolar', 'dolary'], '£': ['funt', 'funty'], '¥': ['jen', 'jeny'],
      '₩': ['won', 'wony'] } as Record<string, [string, string]>)[sym];
    const name = int === 1n ? one : many;
    // The fold only merges a two digit fraction into a "złoty" amount, so a price with cents is read as a decimal.
    if (frac !== null && frac !== '00') return `${L.decimal(int, frac, ',')} ${name}`;
    return `${cardinal(int)} ${name}`;
  },
  moneyWord: /^[ \u00a0\u202f]?(euro|dolary|dolar|jeny|jen|funty|funt|złotych|złoty|złote|zł)(?![\p{L}])/u,
  moneyWithWord(int, frac, word) {
    const main = frac === '00' ? `${cardinal(int)} ${word}` : `${L.decimal(int, frac, ',')} ${word}`;
    return main;
  },
  passes: [
    // "31 tys." / "5 mln" / "2 mld": Polish writes the scale as an abbreviation. The scoring side expands the same
    // abbreviations before its fold, so the number is scaled here too and both sides read the same value.
    (s: string) => sub(s, /(?<![\d.,])(\d+(?:[.,]\d+)?)[ \u00a0\u202f]*(tys|mln|mld)(?![\p{L}])/gu,
      (m) => {
        const mult = m[2] === 'tys' ? 1000n : m[2] === 'mln' ? 1000000n : 1000000000n;
        const [int, frac] = m[1].replace(',', '.').split('.');
        const scaled = BigInt(int) * mult + (frac ? BigInt(Math.round(Number(`0.${frac}`) * Number(mult))) : 0n);
        return cardinal(scaled);
      }),
    // "9.45 rano", "5 po południu": the scoring side only reads a dotted time before a time-of-day word. A colon
    // separated time is read whatever follows it, so the pass only takes the dotted form.
    (s: string) => sub(s, /(?<![\d.,])([01]?\d|2[0-3])\.([0-5]\d)(?=[ \u00a0\u202f]+(?:rano|wieczorem|po południu|nocą)\b)/gu,
      (m) => L.time(+m[1], +m[2], { before: '', after: '', prev: '', next: '' })),
    // "1. miejsce", "3 marca": a two digit ordinal abbreviation. More digits ("100. rozdział") stay a plain number,
    // so their dot cannot be mistaken for thousands grouping.
    (s: string) => sub(s, /(?<![\d.,])(\d{1,2})\.(?=[ \u00a0\u202f]+\p{L})/gu, (m, ctx) => ordinal(+m[1], ctx.after)),
  ],
};

export const verbalize = (text: string): string => verbalizeWith(L, text);
