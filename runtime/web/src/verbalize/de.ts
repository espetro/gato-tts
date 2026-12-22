// German. Numbers below a million are one word ("zweitausendsiebenundvierzig"), the usual written form in print.
import { verbalizeWith, sub, type Lang, type Ctx } from './core.ts';
import type { Net } from './net.ts';

// Spelling-aloud letter names ("zett", "ypsilon", "fau"); "@" keeps the borrowed "at".
const NET: Net = {
  at: 'at', dot: 'Punkt', slash: 'Schrägstrich', dash: 'Bindestrich', under: 'Unterstrich',
  letters: { a: 'a', b: 'be', c: 'ce', d: 'de', e: 'e', f: 'ef', g: 'ge', h: 'ha', i: 'i', j: 'jot', k: 'ka',
    l: 'el', m: 'em', n: 'en', o: 'o', p: 'pe', q: 'ku', r: 'er', s: 'es', t: 'te', u: 'u', v: 'fau',
    w: 'we', x: 'iks', y: 'ypsilon', z: 'zett' },
  tlds: { com: 'com', org: 'org', net: 'net', edu: 'edu', gov: 'gov', info: 'info' },
};

// Suite abbreviations stay verbatim ("Dr.", "Prof.", "Hauptstr.", "ca."); masked while numbers are spoken.
const ABBR = /\b(?:Dr|Prof|ca|bzw|usw|etc|ggf|ca)\.|\bz\.B\.|\bd\.h\.|\b(?:Hauptstr|Str|Allee|Platz)\./g;

const U = ['null', 'eins', 'zwei', 'drei', 'vier', 'fünf', 'sechs', 'sieben', 'acht', 'neun', 'zehn', 'elf', 'zwölf', 'dreizehn',
  'vierzehn', 'fünfzehn', 'sechzehn', 'siebzehn', 'achtzehn', 'neunzehn'];
const T = ['', '', 'zwanzig', 'dreißig', 'vierzig', 'fünfzig', 'sechzig', 'siebzig', 'achtzig', 'neunzig'];
const MONTHS = ['Januar', 'Februar', 'März', 'April', 'Mai', 'Juni', 'Juli', 'August', 'September', 'Oktober', 'November', 'Dezember'];
const MONTH_RE = MONTHS.join('|');

/** `tail` is true when nothing follows inside the compound, so 1 reads "eins" instead of "ein" */
function below1000(n: number, tail: boolean, lead: boolean): string {
  const h = Math.floor(n / 100), r = n % 100;
  let out = h ? (h === 1 ? (lead ? '' : 'ein') : U[h]) + 'hundert' : '';
  if (r) {
    if (r < 20) out += r === 1 && !tail ? 'ein' : U[r];
    else out += (r % 10 ? (r % 10 === 1 ? 'ein' : U[r % 10]) + 'und' : '') + T[Math.floor(r / 10)];
  }
  return out;
}

export function cardinal(n: bigint): string {
  if (n === 0n) return 'null';
  const out: string[] = [];
  let rest = n;
  for (const [unit, one, many] of [[1000000000000n, 'Billion', 'Billionen'], [1000000000n, 'Milliarde', 'Milliarden'], [1000000n, 'Million', 'Millionen']] as const) {
    const q = rest / unit;
    if (q) out.push(q === 1n ? `eine ${one}` : `${cardinal(q)} ${many}`);
    rest %= unit;
  }
  const th = Number(rest / 1000n), r = Number(rest % 1000n);
  let low = '';
  if (th) low += (th === 1 ? '' : below1000(th, false, !out.length)) + 'tausend';
  if (r) low += below1000(r, true, !th && !out.length);
  if (low) out.push(low);
  return out.join(' ');
}

const year = (y: number) => (y >= 1100 && y < 2000 ? below1000(Math.floor(y / 100), false, false) + 'hundert' + (y % 100 ? below1000(y % 100, true, false) : '') : cardinal(BigInt(y)));

const ORD_STEM: Record<number, string> = { 1: 'erst', 3: 'dritt', 7: 'siebt', 8: 'acht' };
export function ordinalStem(n: number): string {
  const r = n % 100;
  if (r >= 1 && r < 20) {
    const head = n - r ? cardinal(BigInt(n - r)) : '';
    return head + (ORD_STEM[r] ?? U[r] + 't');
  }
  return cardinal(BigInt(n)) + 'st';
}

/** ending from the word before the number: "am dritten", "der dritte" */
function ending(before: string): string {
  const w = /([\p{L}]+)\s*$/u.exec(before)?.[1]?.toLowerCase() ?? '';
  if (/^(am|vom|zum|zur|beim|im|ins|dem|den|des|seit|ab|bis|einem|einen|einer|eines)$/.test(w)) return 'en';
  if (w === 'ein') return 'er';
  return 'e';
}

/** a count of one before a noun is "ein" / "eine" */
function counted(n: bigint, ctx: Ctx): string {
  const w = cardinal(n);
  if (n !== 1n) return w;
  const noun = /^[ \u00a0\u202f]*(\p{Lu}[\p{L}]*)/u.exec(ctx.after)?.[1];
  if (!noun) return w;
  return /^(Million|Milliarde|Billion|Stunde|Minute|Sekunde|Woche|Person|Seite|Tonne|Meile)$/.test(noun) ? 'eine' : 'ein';
}

function time(h: number, min: number): string {
  return `${h === 1 ? 'ein' : cardinal(BigInt(h))} Uhr${min ? ' ' + cardinal(BigInt(min)) : ''}`;
}

const L: Lang = {
  group: '.\\u00a0\\u202f',
  plus: 'plus', minus: 'minus', percent: 'Prozent', dot: 'Punkt',
  net: NET,
  abbr: ABBR,
  codeWords: /(Durchwahl|Apparat|Postleitzahl|PIN)\s*$/i,
  cardinal: (n, ctx) => (ctx ? counted(n, ctx) : cardinal(n)),
  digit: (d) => U[+d],
  decimal(int, frac, sep) {
    return `${cardinal(int)} ${sep === '.' ? 'Punkt' : 'Komma'} ${[...frac].map((d) => U[+d]).join(' ')}`;
  },
  date(y, m, d, ctx) {
    return `${ordinalStem(d)}${ending(ctx.before)} ${MONTHS[m - 1]}${y === null ? '' : ' ' + year(y)}`;
  },
  time: (h, min) => time(h, min),
  year(n, ctx) {
    if (n < 1100 || n > 1999) return null;
    const dated = new RegExp(`(?:Jahr|Jahre|Jahres|seit|anno|Anfang|Ende|Sommer|Winter|Herbst|Frühjahr|${MONTH_RE})\\s*$`).test(ctx.before)
      || (/\b(im|von|bis|um|nach|vor)\s*$/i.test(ctx.before) && !/^[ \u00a0]*\p{Lu}/u.test(ctx.after));
    return dated ? year(n) : null;
  },
  currency(sym, int, frac) {
    const name = ({ '€': 'Euro', '$': 'Dollar', '£': 'Pfund', '¥': 'Yen', '₩': 'Won' } as Record<string, string>)[sym];
    if (frac !== null && frac.length !== 2) return `${L.decimal(int, frac, ',')} ${name}`;
    const main = `${int === 1n ? 'ein' : cardinal(int)} ${name}`;
    return frac === null || frac === '00' ? main : `${main} ${cardinal(BigInt(frac))}`;
  },
  moneyWord: /^[ \u00a0\u202f]?(Euro|Dollar|Pfund|Franken|Mark)(?![\p{L}])/u,
  moneyWithWord(int, frac, word) {
    const main = `${int === 1n ? 'ein' : cardinal(int)} ${word}`;
    return frac === '00' ? main : `${main} ${cardinal(BigInt(frac))}`;
  },
  passes: [
    // "9:45 Uhr", "9.45 Uhr", "17 Uhr": the word Uhr moves between hour and minutes
    (s) => sub(s, /(?<![\d.,:])([01]?\d|2[0-4])(?:[:.]([0-5]\d))?[ \u00a0\u202f]?Uhr(?![\p{L}])/gu, (m) => time(+m[1], +(m[2] ?? 0))),
    // "3. März", "2. Platz", "im 19. Jahrhundert", "der 2. Versuch"
    (s) => sub(s, /(?<![\d.,])(\d{1,3})\.(?=[ \u00a0\u202f]*\p{L})/gu, (m, ctx) => {
      const noun = new RegExp(`^[ \\u00a0\\u202f]*(?:${MONTH_RE}|Platz|Mal|Stock|Klasse|Teil|Jahrhundert|Weltkrieg)`, 'u').test(ctx.after);
      const article = /\b(der|die|das|am|im|vom|zum|zur|beim|den|dem|des|ein|eine|einen|einem)\s*$/i.test(ctx.before)
        && /^[ \u00a0\u202f]*\p{Lu}/u.test(ctx.after);
      return noun || article ? ordinalStem(+m[1]) + ending(ctx.before) : null;
    }),
    // year after "3. März"
    (s) => sub(s, new RegExp(`(?<=(?:${MONTH_RE}) )(1[1-9]\\d\\d)(?![\\d.,])`, 'g'), (m) => year(+m[1])),
  ],
};

export const verbalize = (text: string): string => verbalizeWith(L, text);
