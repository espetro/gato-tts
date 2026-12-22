// English, for uniformity only: reuses the number words of the G2P port. The browser G2P path keeps using
// ../g2p/normalize.mjs, which mirrors the reference frontend; this module is not wired into it.
import { cardinal, ordinal, year } from '../g2p/numwords.mjs';
import { verbalizeWith, sub, type Lang } from './core.ts';
import type { Net } from './net.ts';

const NET: Net = {
  at: 'at', dot: 'dot', slash: 'slash', dash: 'dash', under: 'underscore',
  letters: { a: 'a', b: 'b', c: 'c', d: 'd', e: 'e', f: 'f', g: 'g', h: 'h', i: 'i', j: 'j', k: 'k', l: 'l',
    m: 'm', n: 'n', o: 'o', p: 'p', q: 'q', r: 'r', s: 's', t: 't', u: 'u', v: 'v', w: 'w', x: 'x', y: 'y', z: 'z' },
  tlds: { com: 'com', org: 'org', net: 'net', edu: 'edu', gov: 'gov', info: 'info' },
};

// Suite abbreviations stay verbatim ("Dr.", "St.", "Ave.", "p.m."); masked while numbers are spoken.
const ABBR = /\b(?:Dr|Prof|Mr|Mrs|Ms|St|Ave|Rd|Jr|Sr|vs|etc)\.|\bp\.\s?m\.|\ba\.\s?m\.|\be\.g\.|\bi\.e\./gi;

const D = ['zero', 'one', 'two', 'three', 'four', 'five', 'six', 'seven', 'eight', 'nine'];
const MONTHS = ['January', 'February', 'March', 'April', 'May', 'June', 'July', 'August', 'September', 'October', 'November', 'December'];
const MONTH_RE = MONTHS.join('|');

const L: Lang = {
  group: ',',
  plus: 'plus', minus: 'minus', percent: 'percent', dot: 'point',
  codeWords: /(extension|ext\.|PIN|zip code)\s*$/i,
  net: NET,
  abbr: ABBR,
  codeGroupSep: ', ',
  monthFirst: true,
  cardinal: (n) => cardinal(n),
  digit: (d) => D[+d],
  decimal: (int, frac) => `${cardinal(int)} point ${[...frac].map((d) => D[+d]).join(' ')}`,
  date: (y, m, d) => `${MONTHS[m - 1]} ${ordinal(d)}${y === null ? '' : ', ' + year(y)}`,
  time: (h, min) => `${cardinal(h)}${min === 0 ? " o'clock" : min < 10 ? ' oh ' + D[min] : ' ' + cardinal(min)}`,
  year: (n, ctx) => (n >= 1100 && n <= 2099 && new RegExp(`(?:\\b(?:in|since|year|born)|(?:${MONTH_RE})(?: [\\w-]+,)?)\\s*$`, 'i').test(ctx.before) ? year(n) : null),
  currency(sym, int, frac) {
    const [one, many] = ({ '€': ['euro', 'euros'], '$': ['dollar', 'dollars'], '£': ['pound', 'pounds'], '¥': ['yen', 'yen'], '₩': ['won', 'won'] } as Record<string, [string, string]>)[sym];
    if (frac !== null && frac.length !== 2) return `${L.decimal(int, frac, '.')} ${many}`;
    const main = `${cardinal(int)} ${int === 1n ? one : many}`;
    if (frac === null || frac === '00') return main;
    const c = Number(frac);
    const cent = sym === '£' ? (c === 1 ? 'penny' : 'pence') : c === 1 ? 'cent' : 'cents';
    return `${main} and ${cardinal(c)} ${cent}`;
  },
  passes: [
    // "$5M", "$2.5bn"
    (s) => sub(s, /\$(\d+)(?:\.(\d+))?[ ]?(k|K|M|B|bn)(?![\p{L}\d])/gu, (m) =>
      `${m[2] ? L.decimal(BigInt(m[1]), m[2], '.') : cardinal(m[1])} ${({ k: 'thousand', m: 'million', b: 'billion' } as Record<string, string>)[m[3][0].toLowerCase()]} dollars`),
    // decades: "1990s", "the 80s"
    (s) => sub(s, /(?<![\d.,])(1[1-9]\d0|20\d0|[2-9]0)s(?![\p{L}\d])/gu, (m) =>
      (m[1].length === 4 ? year(+m[1]) : cardinal(m[1])).replace(/y$/, 'ie') + 's'),
    (s) => sub(s, /(?<![\d.,])(\d{1,9})(?:st|nd|rd|th)(?![\p{L}\d])/gu, (m) => ordinal(+m[1])),
    (s) => sub(s, /(?<![\d.,:])(1[0-2]|0?[1-9]):00(?=\s*[ap]\.?m)/gi, (m) => cardinal(+m[1])),
  ],
};

export const verbalize = (text: string): string => verbalizeWith(L, text);
