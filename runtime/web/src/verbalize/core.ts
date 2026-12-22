// Shared scanner. Each language supplies number words plus a few formatting hooks; this file finds the numeric
// tokens, parses them by locale and replaces only them. Passes run in priority order and each one removes the
// digits it handled, so later passes never see them again.

import { speakUrl, speakEmail, type Net } from './net.ts';

export interface Ctx {
  /** text before the match (already verbalized up to this point) */
  before: string;
  /** text after the match */
  after: string;
  /** lower-cased word right before / after the match, '' when none */
  prev: string;
  next: string;
}

export interface Lang {
  /** grouping characters accepted as thousands separators, as a regex class body */
  group: string;
  /** characters that mean "decimal point" in this locale */
  plus: string;
  minus: string;
  percent: string;
  /** spoken separator of version numbers and IPs (1.2.3) */
  dot: string;
  /** joins the digits of a spelled group, default ' ' */
  digitJoin?: string;
  cardinal(n: bigint, ctx?: Ctx): string;
  /** digit by digit, used for phones, codes and leading zeros */
  digit(d: string): string;
  /** `sep` is the separator character that was written */
  decimal(int: bigint, frac: string, sep: string, ctx?: Ctx): string;
  /** y/m/d already validated */
  date(y: number | null, m: number, d: number, ctx: Ctx): string;
  /** numeric date field order for d/m/y style dates */
  monthFirst?: boolean;
  time(h: number, min: number, ctx: Ctx): string;
  /** language specific passes (ordinals, "9 h 45", counters, dates written with words) */
  passes?: ((s: string) => string)[];
  /** currency symbol -> spoken name for a given amount */
  currency(symbol: string, int: bigint, frac: string | null): string;
  /** words that turn a two-decimal amount into a money reading, e.g. "euros" */
  moneyWord?: RegExp;
  moneyWithWord?(int: bigint, frac: string, word: string): string;
  /** spelled into an ungrouped four digit number when the context says it is a year */
  year?(n: number, ctx: Ctx): string | null;
  /** words after which a digit run is read one by one ("extension 4407") */
  codeWords: RegExp;
  codeGroupSep?: string;
  /** URL/e-mail spoken-form vocabulary (letter names, at/dot/slash/dash/underscore, common TLDs) */
  net?: Net;
  /** abbreviations that keep their written form (Dr., Av., ca., …); they are masked while numbers are spoken */
  abbr?: RegExp;
}

const LETTER = /[\p{L}\p{M}]/u;

/** hooks only ever look next to the match, so they get a window: that keeps long inputs linear */
const WINDOW = 80;

export function context(before: string, after: string): Ctx {
  const prev = /([\p{L}\p{M}]+)[.]?[\s\u00a0\u202f]*$/u.exec(before)?.[1] ?? '';
  const next = /^[\s\u00a0\u202f]*([\p{L}\p{M}]+)/u.exec(after)?.[1] ?? '';
  return { before, after, prev: prev.toLowerCase(), next: next.toLowerCase() };
}

/** regex replace that hands the callback a Ctx; returning null keeps the match */
export function sub(s: string, re: RegExp, fn: (m: RegExpExecArray, ctx: Ctx) => string | null): string {
  let out = '';
  let last = 0;
  for (const m of s.matchAll(re)) {
    const start = m.index!;
    if (start < last) continue;
    const end = start + m[0].length;
    const gap = s.slice(last, start);
    const before = (out.slice(-WINDOW) + gap).slice(-WINDOW);
    const r = fn(m as RegExpExecArray, context(before, s.slice(end, end + WINDOW)));
    out += gap + (r === null ? m[0] : r);
    last = end;
  }
  return out + s.slice(last);
}

/** digit string read as a whole number; leading zeros and absurd lengths are read digit by digit */
export function whole(L: Lang, d: string, ctx?: Ctx): string {
  if ((d.length > 1 && d[0] === '0') || d.length > 15) return spell(L, d);
  return L.cardinal(BigInt(d), ctx);
}

export function spell(L: Lang, d: string): string {
  return [...d].map((c) => L.digit(c)).join(L.digitJoin ?? ' ');
}

function phone(L: Lang, raw: string): string {
  const plus = raw.startsWith('+') ? L.plus + ' ' : '';
  const groups = raw.match(/\d+/g) ?? [];
  return plus + groups.map((g) => spell(L, g)).join(L.codeGroupSep ?? ', ');
}

function validDate(m: number, d: number): boolean {
  return m >= 1 && m <= 12 && d >= 1 && d <= 31;
}

const SYMBOLS = '€$£¥₩';

export function verbalizeWith(L: Lang, text: string): string {
  // full-width digits are the only characters folded; everything else is left exactly as written
  let s = text.replace(/[０-９]/g, (c) => String.fromCharCode(c.charCodeAt(0) - 0xfee0));
  // 1. URLs and e-mail addresses -> spoken form: letters spelled, digits as numbers, punctuation as words.
  // This runs even on digit-free input, because a URL or address with no digit still has to be spoken.
  const URLRE = /(?:https?:\/\/|www\.)[^\s]*[^\s.,;:!?)"'»]|[\w.+-]+@[\w-]+(?:\.[\w-]+)+/g;
  if (L.net) {
    s = s.replace(URLRE, (tok) => (tok.includes('@') ? speakEmail(L, L.net!, tok) : speakUrl(L, L.net!, tok)));
  } else if (/\d/.test(s)) {
    // without a spelling table the shape is kept and only the digits are spoken
    s = s.replace(URLRE, (tok) =>
      tok.replace(/\d+/g, (d: string, i: number) =>
        (LETTER.test(tok[i - 1] ?? '') ? ' ' : '') + whole(L, d) + (LETTER.test(tok[i + d.length] ?? '') ? ' ' : '')));
  }
  if (!/\d/.test(s)) return s;

  // 1b. abbreviations keep their written form; mask them with private-use letters (never digits) while
  // numbers are spoken, so their full stops never reach the number passes
  const masked: string[] = [];
  if (L.abbr) s = s.replace(L.abbr, (m: string) => `\u0001${String.fromCharCode(0xe000 + (masked.push(m) - 1))}\u0002`);

  // 2. dates
  s = sub(s, /(?<![\d.,/-])(\d{4})([-./])(\d{1,2})\2(\d{1,2})(?![\d/-]|[.,]\d)/g, (m, ctx) =>
    validDate(+m[3], +m[4]) ? L.date(+m[1], +m[3], +m[4], ctx) : null);
  s = sub(s, /(?<![\d.,/-])(\d{1,2})([./-])(\d{1,2})\2(\d{4})(?![\d/-]|[.,]\d)/g, (m, ctx) => {
    const [mo, d] = L.monthFirst ? [+m[1], +m[3]] : [+m[3], +m[1]];
    return validDate(mo, d) ? L.date(+m[4], mo, d, ctx) : null;
  });

  // 3. phone numbers: international prefix, (area) codes, or dashed groups
  s = sub(s, /(?<![\d\p{L}])\+\d(?:[ \u00a0\u202f().-]{0,2}\d){6,}/gu, (m) => phone(L, m[0]));
  s = sub(s, /(?<![\d.,-])(?:\(\d{2,4}\)[ -]?\d{3,4}-\d{3,4}|0\d{1,3}(?:-\d{2,4}){2}|0\d(?:[ .]\d{2}){4}|\d{2,4}(?:-\d{2,4}){2,}|\d{3}-\d{4})(?![\d-])/g,
    (m) => (m[0].replace(/\D/g, '').length >= 7 ? phone(L, m[0]) : null));

  // 4. language specific constructs
  for (const pass of L.passes ?? []) s = pass(s);

  // 5. clock times hh:mm
  s = sub(s, /(?<![\d.,:])([01]?\d|2[0-3]):([0-5]\d)(?![\d:])/g, (m, ctx) => L.time(+m[1], +m[2], ctx));

  // 6. money and percentages, then plain numbers
  const G = L.group;
  const num = `(?:\\d{1,3}(?:[${G}]\\d{3})+(?![\\d])|\\d+)(?:[.,]\\d+)?`;
  const parse = (raw: string) => {
    const grouped = new RegExp(`^(\\d{1,3}(?:[${G}]\\d{3})+)(?:([.,])(\\d+))?$`).exec(raw);
    if (grouped) return { int: grouped[1].replace(/\D/g, ''), sep: grouped[2] ?? '', frac: grouped[3] ?? null, grouped: true };
    const [, int, sep, frac] = /^(\d+)(?:([.,])(\d+))?$/.exec(raw)!;
    return { int, sep: sep ?? '', frac: frac ?? null, grouped: false };
  };
  const money = (sym: string, raw: string) => {
    const p = parse(raw);
    return p.int.length > 15 ? spell(L, p.int) : L.currency(sym, BigInt(p.int), p.frac);
  };
  // dot versions / IPs (1.2.3) that are not thousands grouping
  s = sub(s, /(?<![\d.,])\d+(?:\.\d+){2,}(?![\d])/g, (m) =>
    /^\d{1,3}(\.\d{3})+$/.test(m[0]) && G.includes('.') ? null : m[0].split('.').map((g) => whole(L, g)).join(` ${L.dot} `));
  s = sub(s, new RegExp(`([${SYMBOLS}])[ \\u00a0\\u202f]?(${num})`, 'g'), (m) => money(m[1], m[2]));
  s = sub(s, new RegExp(`(?<![\\d.,])(${num})[ \\u00a0\\u202f]?([${SYMBOLS}])`, 'g'), (m) => money(m[2], m[1]));

  s = sub(s, new RegExp(`(?<![\\d]|\\d[.,])(-(?=\\d))?(${num})([ \\u00a0\\u202f]?%)?`, 'g'), (m, ctx) => {
    const [, neg, raw, pct] = m;
    const p = parse(raw);
    // a hyphen is a minus sign only when it does not join two things
    const isMinus = neg && !/[\p{L}\d]$/u.test(ctx.before);
    const lead = neg ? (isMinus ? L.minus + ' ' : '-') : '';
    let words: string;
    const next = L.moneyWord && p.frac?.length === 2 ? L.moneyWord.exec(ctx.after) : null;
    if (next && L.moneyWithWord) {
      // consume the currency word too: handled by the marker below
      words = `\u0001${p.int}|${p.frac}\u0001`;
    } else if (p.frac !== null) {
      words = L.decimal(BigInt(p.int), p.frac, p.sep, ctx);
    } else if (L.codeWords.test(ctx.before)) {
      words = spell(L, p.int);
    } else {
      const y = !p.grouped && p.int.length === 4 && !pct && L.year ? L.year(+p.int, ctx) : null;
      words = y ?? whole(L, p.int, ctx);
    }
    return lead + words + (pct ? ' ' + L.percent : '');
  });

  if (L.moneyWithWord) {
    s = s.replace(/\u0001(\d+)\|(\d\d)\u0001[ \u00a0\u202f]?([\p{L}]+)/gu, (_, int, frac, word) => L.moneyWithWord!(BigInt(int), frac, word));
  }

  // 7. nothing numeric may reach the model: odd leftovers ("1,2,3") are read one run at a time
  if (masked.length) s = s.replace(/\u0001(\D)\u0002/g, (_, c) => masked[(c.codePointAt(0) ?? 0xe000) - 0xe000]);
  return s.replace(/\d+/g, (d) => whole(L, d));
}

/** adds a space where replacing a digit run would glue number words to adjacent letters */
export function separate(text: string, after: RegExp | null = LETTER): string {
  let s = text.replace(/(\p{L})(?=\d)/gu, '$1 ');
  if (after) s = s.replace(/(\d)(?=\p{L})/gu, '$1 ');
  return s;
}
