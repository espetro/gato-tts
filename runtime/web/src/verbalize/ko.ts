// Korean. v1 policy: Sino-Korean by default (money, dates, minutes, ranks, large numbers); native numerals for
// hours and for small counts (under 100) before a native counter. Words are spaced by 만 units (맞춤법 §44).
import { verbalizeWith, sub, spell, type Lang } from './core.ts';
import type { Net } from './net.ts';

// Latin letters keep their English names as Koreanized in IT speech ("에이", "씨", …); TLDs read as syllables.
const NET: Net = {
  at: '골뱅이', dot: '점', slash: '슬래시', dash: '대시', under: '언더스코어',
  letters: { a: '에이', b: '비', c: '씨', d: '디', e: '이', f: '에프', g: '지', h: '에이치', i: '아이', j: '제이',
    k: '케이', l: '엘', m: '엠', n: '엔', o: '오', p: '피', q: '큐', r: '알', s: '에스', t: '티', u: '유',
    v: '브이', w: '더블유', x: '엑스', y: '와이', z: '제트' },
  tlds: { com: '컴', org: '오알지', net: '넷', edu: '이디유', gov: '지오브이', kr: '케이알', or: '오알', info: '인포' },
};

// Suite abbreviations stay verbatim (KTX); masked while numbers are spoken.
const ABBR = /(?:KTX|KBS|SBS|MBC|TV|CEO|CTO|USA|NBA|DNA|MRI)/g;

const S = ['영', '일', '이', '삼', '사', '오', '육', '칠', '팔', '구'];
const PLACE = ['', '십', '백', '천'];
const GROUP = ['', '만', '억', '조'];

function below10000(n: number): string {
  let out = '';
  for (let p = 3; p >= 0; p--) {
    const d = Math.floor(n / 10 ** p) % 10;
    if (d) out += (d === 1 && p > 0 ? '' : S[d]) + PLACE[p];
  }
  return out;
}

export function sino(n: bigint): string {
  if (n === 0n) return '영';
  const out: string[] = [];
  for (let g = 3; g >= 0; g--) {
    const v = Number((n / 10000n ** BigInt(g)) % 10000n);
    // 10000 is "만", not "일만"; 100000000 stays "일억"
    if (v) out.push((g === 1 && v === 1 && !out.length ? '' : below10000(v)) + GROUP[g]);
  }
  return out.join(' ');
}

const N1 = ['', '한', '두', '세', '네', '다섯', '여섯', '일곱', '여덟', '아홉'];
const N10 = ['', '열', '스물', '서른', '마흔', '쉰', '예순', '일흔', '여든', '아흔'];
export function native(n: number): string {
  if (n <= 0 || n > 99) return sino(BigInt(n));
  if (n === 20) return '스무';
  return N10[Math.floor(n / 10)] + N1[n % 10];
}

const NATIVE_COUNTERS = '개(?!월|년|국)|명|살|마리|잔|병|권|장(?!관)|곳|군데|가지|벌|채|그루|송이|켤레|시간|시(?!즌|스)|달(?!러)|번째|배(?!럴)';
const SINO_COUNTERS = '년|개월|월|일|분|초|원|달러|엔|유로|위안|등|층|호|번|도|퍼센트|주|회|세|점|위|차|킬로|미터|그램|리터';
const COUNTER = `(?:${NATIVE_COUNTERS}|${SINO_COUNTERS})`;
const INT = '\\d{1,3}(?:,\\d{3})+|\\d+';

const month = (m: number) => (m === 6 ? '유' : m === 10 ? '시' : sino(BigInt(m))) + '월';
const date = (y: number | null, m: number, d: number) => `${y === null ? '' : sino(BigInt(y)) + '년 '}${month(m)} ${sino(BigInt(d))}일`;

const L: Lang = {
  group: ',',
  plus: '플러스', minus: '마이너스', percent: '퍼센트', dot: '점', digitJoin: '',
  net: NET,
  abbr: ABBR,
  codeWords: /(내선|우편번호|비밀번호)\s*$/,
  codeGroupSep: ', ',
  cardinal: (n) => sino(n),
  digit: (d) => (d === '0' ? '공' : S[+d]),
  decimal: (int, frac) => `${sino(int)} 점 ${[...frac].map((d) => S[+d]).join('')}`,
  date: (y, m, d) => date(y, m, d),
  time: (h, min) => `${h === 0 ? '영' : h > 12 ? sino(BigInt(h)) : native(h)} 시${min ? ' ' + sino(BigInt(min)) + ' 분' : ''}`,
  currency(sym, int, frac) {
    const name = ({ '€': '유로', '$': '달러', '£': '파운드', '¥': '엔', '₩': '원' } as Record<string, string>)[sym];
    return `${frac === null ? sino(int) : L.decimal(int, frac, '.')} ${name}`;
  },
  passes: [
    (s) => sub(s, /(?<![\d.,])(1[0-2]|0?[1-9])월/g, (m) => month(+m[1])),
    // extension numbers: "내선 4407번"
    (s) => sub(s, /(?<=내선(?: |번호 )?)\d+/g, (m) => spell(L, m[0]) + (/^\p{L}/u.test(m.input.slice(m.index + m[0].length)) ? ' ' : '')),
    (s) => sub(s, /제[ ]?(\d+)/g, (m) => '제' + sino(BigInt(m[1]))),
    // integer followed by a counter; decimals are left to the generic pass
    (s) => sub(s, new RegExp(`(?<![\\d.,])(${INT})[ ]?(?=(${COUNTER}))`, 'g'), (m, ctx) => {
      const raw = m[1].replace(/,/g, '');
      if (raw.length > 15 || (raw.length > 1 && raw[0] === '0')) return spell(L, raw) + ' ';
      const counter = m[2];
      const n = BigInt(raw);
      if (counter === '번째') return (n === 1n ? '첫' : n < 100n ? native(Number(n)) : sino(n)) + ' ';
      const isNative = new RegExp(`^(?:${NATIVE_COUNTERS})$`).test(counter)
        // "24시간" upwards and clock hours 13-23 are read in Sino-Korean
        && n > 0n && n < 100n && !(counter === '시' && n > 12n) && !(counter === '시간' && n >= 24n) && !(counter === '달' && ctx.after.startsWith('달러'));
      return (isNative ? native(Number(n)) : sino(n)) + ' ';
    }),
  ],
};

export const verbalize = (text: string): string => verbalizeWith(L, text);
