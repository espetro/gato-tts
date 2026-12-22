// Number to English words, written from the behaviour of the reference frontend (US/UK-hybrid "and" style,
// e.g. "one thousand, two hundred and forty-seven"). Original implementation; verified against fixtures
// generated from the Python reference (test/fixtures/num2words.json), not derived from any library source.
const ONES = ['zero', 'one', 'two', 'three', 'four', 'five', 'six', 'seven', 'eight', 'nine', 'ten', 'eleven', 'twelve',
  'thirteen', 'fourteen', 'fifteen', 'sixteen', 'seventeen', 'eighteen', 'nineteen'];
const TENS = ['', '', 'twenty', 'thirty', 'forty', 'fifty', 'sixty', 'seventy', 'eighty', 'ninety'];
const SCALES = ['', 'thousand', 'million', 'billion', 'trillion', 'quadrillion', 'quintillion', 'sextillion', 'septillion',
  'octillion', 'nonillion', 'decillion'];

function below100(n) { return n < 20 ? ONES[n] : TENS[Math.floor(n / 10)] + (n % 10 ? '-' + ONES[n % 10] : ''); }
function below1000(n) {
  const h = Math.floor(n / 100), r = n % 100;
  if (!h) return below100(r);
  return ONES[h] + ' hundred' + (r ? ' and ' + below100(r) : '');
}

export function cardinal(input) {
  let n = BigInt(input);
  if (n < 0n) return 'minus ' + cardinal(-n);
  if (n < 1000n) return below1000(Number(n));
  let k = 0; while (n >= 1000n ** BigInt(k + 1)) k++;
  const unit = 1000n ** BigInt(k);
  const head = cardinal(n / unit) + ' ' + SCALES[k];
  const rest = n % unit;
  if (rest === 0n) return head;
  return head + (rest < 100n ? ' and ' : ', ') + cardinal(rest);
}

const ORD_IRREG = { one: 'first', two: 'second', three: 'third', five: 'fifth', eight: 'eighth', nine: 'ninth', twelve: 'twelfth' };
export function ordinal(n) {
  const c = cardinal(n);
  const m = /^(.*?)([a-z]+)$/.exec(c);
  const [, pre, last] = m;
  let o;
  if (ORD_IRREG[last]) o = ORD_IRREG[last];
  else if (last.endsWith('y')) o = last.slice(0, -1) + 'ieth';
  else o = last + 'th';
  return pre + o;
}

export function year(n) {
  const high = Math.floor(n / 100), low = n % 100;
  if (high % 10 === 0 && low < 10) return cardinal(n);
  return cardinal(high) + (low === 0 ? ' hundred' : low < 10 ? ' oh-' + ONES[low] : ' ' + cardinal(low));
}

// decimal given as a string like "3.14159" or "1023.40": digits after the point are read one by one, as the
// reference does after Python's float round-trip (trailing zeros vanish, integer-valued floats read as integers).
export function decimal(s) {
  const f = Number(s);
  if (Number.isInteger(f)) return cardinal(f);   // "1.0" reads as "one", as in the reference
  let t = String(f);
  if (/e/i.test(t)) t = f.toFixed(12).replace(/0+$/, '');
  const [a, b] = t.split('.');
  return cardinal(a) + ' point ' + [...b].map((d) => ONES[+d]).join(' ');
}
