// Text normalisation to spoken form before G2P. Port of the reference frontend's tts_norm (Apache-2.0 kitten
// frontend); number words come from our own numwords.mjs.
import { cardinal, ordinal, year as yearWords } from './numwords.mjs';

const MONTHS = ['January', 'February', 'March', 'April', 'May', 'June', 'July', 'August', 'September', 'October', 'November', 'December'];
const UNITS = {
  km: 'kilometres', mi: 'miles', cm: 'centimetres', mm: 'millimetres', kg: 'kilograms', lb: 'pounds', lbs: 'pounds',
  oz: 'ounces', ml: 'millilitres', l: 'litres', ft: 'feet', in: 'inches', hr: 'hours', hrs: 'hours', min: 'minutes',
  mins: 'minutes', sec: 'seconds', secs: 'seconds', ms: 'milliseconds', gb: 'gigabytes', mb: 'megabytes', kb: 'kilobytes',
  tb: 'terabytes', hz: 'hertz', khz: 'kilohertz', mhz: 'megahertz', ghz: 'gigahertz', kw: 'kilowatts', mph: 'miles per hour',
  kph: 'kilometres per hour',
};
const MAG = { k: 'thousand', m: 'million', b: 'billion', t: 'trillion' };
const FRACTIONS = { '1/2': 'a half', '1/3': 'a third', '2/3': 'two thirds', '1/4': 'a quarter', '3/4': 'three quarters', '1/8': 'an eighth' };
const ABBREV = {
  mr: 'Mister', mrs: 'Missus', ms: 'Miss', dr: 'Doctor', prof: 'Professor', rev: 'Reverend', hon: 'Honourable',
  ext: 'extension', approx: 'approximately', vs: 'versus', est: 'estimated', dept: 'department', univ: 'university',
  fig: 'figure', eq: 'equation', ref: 'reference', vol: 'volume', incl: 'including', excl: 'excluding', min: 'minimum',
  max: 'maximum', avg: 'average', mt: 'mount', ft: 'fort', appt: 'appointment', pp: 'pages', jr: 'Junior', sr: 'Senior',
  inc: 'Incorporated', ltd: 'Limited', corp: 'Corporation', mins: 'minutes', hrs: 'hours', wks: 'weeks', yrs: 'years',
};
const DAYS = { Mon: 'Monday', Tue: 'Tuesday', Tues: 'Tuesday', Wed: 'Wednesday', Weds: 'Wednesday', Thu: 'Thursday',
  Thur: 'Thursday', Thurs: 'Thursday', Fri: 'Friday', Sat: 'Saturday', Sun: 'Sunday' };
const MONTHS_ABBR = { Jan: 'January', Feb: 'February', Mar: 'March', Apr: 'April', Jun: 'June', Jul: 'July', Aug: 'August',
  Sep: 'September', Sept: 'September', Oct: 'October', Nov: 'November', Dec: 'December' };
const SYMBOLS = [['%', ' percent '], ['&', ' and '], ['@', ' at '], ['+', ' plus '], ['=', ' equals '], ['×', ' times '],
  ['÷', ' divided by '], ['<', ' less than '], ['>', ' greater than '], ['~', ' about '], ['°', ' degrees '], ['€', ' euros '],
  ['£', ' pounds '], ['¥', ' yen '], ['©', ' copyright '], ['™', ' trademark '], ['§', ' section ']];
const ROMAN = { i: 1, ii: 2, iii: 3, iv: 4, v: 5, vi: 6, vii: 7, viii: 8, ix: 9, x: 10, xi: 11, xii: 12 };
const ROMAN_CTX = '(?:chapter|section|part|volume|book|act|phase|appendix|world war|type|class|figure|table|step|stage)';

const card = (n) => cardinal(n);
const intOf = (s) => BigInt(s);
const yearOf = (y) => ((y >= 1100 && y <= 2099) ? yearWords(y) : card(y));
const ordOf = (n) => ordinal(n);
const mb = (m, i) => (m[i] === undefined ? '' : m[i]);
const re = (src, flags = 'g') => new RegExp(src, flags);

function dates(s) {
  s = s.replace(re('\\b(\\d{4})-(\\d{1,2})-(\\d{1,2})\\b'), (all, y, mo, d) => {
    mo = +mo; d = +d;
    if (!(mo >= 1 && mo <= 12 && d >= 1 && d <= 31)) return all;
    return `${MONTHS[mo - 1]} ${ordOf(d)}, ${yearOf(+y)}`;
  });
  s = s.replace(re('\\b(\\d{1,2})/(\\d{1,2})/(\\d{2,4})\\b'), (all, a, b, y) => {
    a = +a; b = +b; y = +y;
    if (!(a >= 1 && a <= 12 && b >= 1 && b <= 31)) return all;
    if (y < 100) y += y < 50 ? 2000 : 1900;
    return `${MONTHS[a - 1]} ${ordOf(b)}, ${yearOf(y)}`;
  });
  s = s.replace(re('\\b(' + MONTHS.join('|') + ')\\s+(\\d{1,2}),?\\s+(\\d{4})\\b', 'gi'),
    (all, mo, d, y) => `${mo} ${ordOf(+d)}, ${yearOf(+y)}`);
  return s;
}

function keepFinalDot(m, out, full, offset) {
  if (!m.endsWith('.')) return out;
  const rest = full.slice(offset + m.length);
  const t = rest.trim();
  if (t === '' || (/^\s/.test(rest) && /^\p{Lu}/u.test(t))) return out + '.';
  return out;
}

function times(s) {
  return s.replace(re('\\b(\\d{1,2}):(\\d{2})(?:\\s*([ap]\\.?m\\.?))?', 'gi'), (m, h, mi, ap, off, full) => {
    h = +h; mi = +mi; const ampm = (ap || '').toLowerCase();
    if (h > 23 || mi > 59) return m;
    let suffix = '';
    if (ampm) suffix = ampm.startsWith('a') ? ' AM' : ' PM';
    else if (h === 0) { h = 12; suffix = ' AM'; }
    let spoken;
    if (mi === 0) spoken = !suffix ? `${card(h)} o'clock` : `${card(h <= 12 ? h : h - 12)}`;
    else if (mi < 10) spoken = `${card(h <= 12 || !suffix ? h : h - 12)} oh ${card(mi)}`;
    else spoken = `${card(h <= 12 || !suffix ? h : h - 12)} ${card(mi)}`;
    return keepFinalDot(m, spoken + suffix, full, off);
  });
}

function bareHour(s) {
  return s.replace(re('\\b(\\d{1,2})\\s*([ap])\\.?m\\.?(?![a-z])', 'gi'), (m, h, a, off, full) => {
    h = +h;
    if (!(h >= 1 && h <= 12)) return m;
    return keepFinalDot(m, `${card(h)} ${a.toLowerCase() === 'a' ? 'AM' : 'PM'}`, full, off);
  });
}

function phones(s) {
  return s.replace(re('\\b(?:\\+?1[-.\\s]?)?(?:\\(\\d{3}\\)|\\d{3})[-.\\s]\\d{3}[-.\\s]?\\d{0,4}\\b'), (m) => {
    const digits = m.replace(/\D/g, '');
    if (!(digits.length >= 7 && digits.length <= 11)) return m;
    const groups = []; let i = 0;
    if (digits.length === 11 && digits[0] === '1') { groups.push('one'); i = 1; }
    for (const [a, b] of [[i, i + 3], [i + 3, i + 6], [i + 6, digits.length]]) {
      if (a < digits.length) groups.push([...digits.slice(a, b)].map((c) => card(+c)).join(' '));
    }
    return groups.filter(Boolean).join(', ');
  });
}

function decimalWords(tok) {
  tok = tok.replace(/,/g, '');
  if (!/\d/.test(tok)) return tok;
  if (tok.includes('.')) {
    const [a, b] = [tok.slice(0, tok.indexOf('.')), tok.slice(tok.indexOf('.') + 1)];
    return `${card(intOf(a || '0'))} point ${[...b].map((d) => card(+d)).join(' ')}`;
  }
  return card(intOf(tok));
}

function money(s) {
  return s.replace(re('\\$\\s?(\\d[\\d,]*(?:\\.\\d+)?)(?:\\s?([KkMmBbTt])\\b)?'), (m, amtRaw, sufRaw) => {
    const amt = amtRaw.replace(/,/g, ''), suf = (sufRaw || '').toLowerCase();
    if (suf) {
      const num = Number(amt);
      const whole = Number.isInteger(num) ? card(Math.trunc(num))
        : `${card(Math.trunc(num))} point ${[...amt.split('.')[1]].map((d) => card(+d)).join(' ')}`;
      return `${whole} ${MAG[suf]} dollars`;
    }
    if (amt.includes('.')) {
      let [d, c] = amt.split('.');
      c = (c + '00').slice(0, 2);
      const dollars = `${card(intOf(d))} dollar${+d === 1 ? '' : 's'}`;
      if (+c) return `${dollars} and ${card(+c)} cent${+c === 1 ? '' : 's'}`;
      return dollars;
    }
    return `${card(intOf(amt))} dollar${+amt === 1 ? '' : 's'}`;
  });
}

const magnitudes = (s) => s.replace(re('\\b(\\d[\\d,]*(?:\\.\\d+)?)\\s*([KMBT])\\b'), (m, n, k) => `${decimalWords(n)} ${MAG[k.toLowerCase()]}`);

function fractions(s) {
  return s.replace(re('\\b(\\d{1,3})/(\\d{1,3})\\b'), (m, a, b) => {
    const key = `${+a}/${+b}`;
    if (FRACTIONS[key]) return FRACTIONS[key];
    if (+b === 0) return m;
    return `${card(+a)} ${ordOf(+b)}${+a !== 1 ? 's' : ''}`;
  });
}

const versions = (s) => s.replace(re('\\b(\\d+)\\.(\\d+)\\.(\\d+)\\b'), (m, a, b, c) => [a, b, c].map((g) => card(intOf(g))).join(' point '));

function units(s) {
  const pat = '\\b(\\d[\\d,]*(?:\\.\\d+)?)\\s?(' + Object.keys(UNITS).sort((a, b) => b.length - a.length).join('|') + ')\\b';
  s = s.replace(re(pat, 'gi'), (m, n, unit) => {
    const val = decimalWords(n);
    let word = UNITS[unit.toLowerCase()];
    if (['1', '1.0'].includes(n.replace(/,/g, ''))) word = word.endsWith('s') ? word.slice(0, -1) : word;
    return `${val} ${word}`;
  });
  s = s.replace(re('([-−]?[\\d.]+)\\s?°\\s?([CF])\\b'), (m, raw, u) => {
    const neg = '-−'.includes(raw[0]);
    const val = decimalWords(neg ? raw.slice(1) : raw);
    return `${neg ? 'minus ' : ''}${val} degrees ${u.toUpperCase() === 'C' ? 'Celsius' : 'Fahrenheit'}`;
  });
  return s;
}

function abbrev(s) {
  s = s.replace(re('\\bSt\\.\\s+(?=[A-Z])'), 'Saint ');
  s = s.replace(re('\\bSt\\.(?=\\s*$)'), 'Street.');
  s = s.replace(re('\\bSt\\.(?=\\s*[\\"\'\\)])'), 'Street.');
  s = s.replace(re('\\bSt\\.(?!\\s+[A-Z])'), 'Street');
  s = s.replace(re('\\bAve\\.'), 'Avenue').replace(re('\\bRd\\.'), 'Road').replace(re('\\bBlvd\\.'), 'Boulevard');
  s = s.replace(re('\\bNo\\.\\s*(?=\\d)'), 'number ').replace(re('\\bNos\\.\\s*(?=\\d)'), 'numbers ');
  for (const [k, v] of Object.entries({ ...DAYS, ...MONTHS_ABBR })) s = s.replace(re(`\\b${k}\\.`), v);
  for (const [k, v] of Object.entries(ABBREV)) s = s.replace(re(`\\b${k}\\.`, 'gi'), v);
  return s;
}

const romans = (s) => s.replace(re(`\\b(${ROMAN_CTX})\\s+([IVX]{1,4})\\b`, 'gi'),
  (m, ctx, r) => (ROMAN[r.toLowerCase()] ? `${ctx} ${card(ROMAN[r.toLowerCase()])}` : m));
const ordinals = (s) => s.replace(re('\\b(\\d+)(?:st|nd|rd|th)\\b', 'gi'), (m, n) => ordOf(intOf(n)));
const ranges = (s) => s.replace(re('\\b(\\d+)\\s?[-–—]\\s?(\\d+)\\b'), (m, a, b) => `${card(intOf(a))} to ${card(intOf(b))}`);

function numbers(s) {
  s = s.replace(re('(?<![\\w.])[-−](\\d)'), 'minus $1');
  return s.replace(re('\\b\\d[\\d,]*(?:\\.\\d+)?\\b'), (tok) => {
    if (!tok.includes(',') && /^\d{4}$/.test(tok) && +tok >= 1100 && +tok <= 2099) return yearOf(+tok);
    return decimalWords(tok);
  });
}

export function normalize(text) {
  let s = String(text).normalize('NFKC');
  s = s.replaceAll('’', "'").replaceAll('‘', "'").replaceAll('“', '"').replaceAll('”', '"')
    .replaceAll('—', ' - ').replaceAll('–', '-').replaceAll('…', '...');
  s = s.replace(re('https?://\\S+|www\\.\\S+'), ' link ');
  s = s.replace(re('\\b[\\w.+-]+@[\\w-]+\\.[\\w.]+\\b'), ' email address ');
  s = s.replace(re('\\be\\.\\s?g\\.', 'gi'), 'for example,');
  s = s.replace(re('\\bi\\.\\s?e\\.', 'gi'), 'that is,');
  s = s.replace(re('\\betc\\.', 'gi'), 'etcetera');
  s = s.replace(re('\\bvs\\.?\\b', 'gi'), 'versus');
  s = dates(s); s = times(s); s = bareHour(s); s = phones(s); s = money(s); s = versions(s);
  s = fractions(s); s = magnitudes(s); s = units(s); s = abbrev(s); s = romans(s); s = ordinals(s); s = ranges(s);
  for (const [k, v] of SYMBOLS) s = s.replaceAll(k, v);
  s = numbers(s);
  s = s.replaceAll(':', ',');
  s = s.replace(/[_*`^|\\/\[\]{}<>]/g, ' ');
  s = s.replace(/\s+([.,!?;])/g, '$1');
  s = s.replace(/([.,!?;])(?=[^\s"',.!?;])/g, '$1 ');
  s = s.replace(/\s{2,}/g, ' ').trim();
  return s;
}
