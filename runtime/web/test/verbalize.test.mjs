// Number verbalization: pinned strings (hardtext suites plus the ugly cases), suite-wide invariants, and
// round-trip properties that read the words back with small parsers written independently of src/verbalize.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync, mkdtempSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { pathToFileURL } from 'node:url';
import { verbalize, languages } from '../src/verbalize/index.ts';
import { build } from '../scripts/build-verbalize.mjs';

const suite = (lang) => readFileSync(new URL(`../../../eval/ttseval/suites/hardtext-${lang}.jsonl`, import.meta.url), 'utf8')
  .trim().split('\n').map((l) => JSON.parse(l));
const byId = Object.fromEntries(languages.flatMap(suite).map((u) => [u.id, u]));

// keys are suite ids or literal input prefixed by the language
const PINNED = {
  es: {
    'es-numbers-001': 'El total es mil doscientas cuarenta y siete unidades a treinta y ocho coma cinco euros cada una.',
    'es-numbers-002': 'La población creció de dos millones cuatrocientos tres mil ciento dieciocho a dos millones quinientos once mil seis en una década.',
    'es-dates-001': 'La reunión es el tres de marzo de dos mil veintisiete a las nueve y cuarenta y cinco de la mañana.',
    'es-currency-001': 'La factura es de mil noventa y nueve euros con noventa y nueve céntimos, pagadera en dólares o en yenes.',
    'es-ordinals-001': 'Llegó en primer lugar, ella en segundo, y empataron en el tercer puesto.',
    'es-phones-001': 'Llama al más tres cuatro, nueve uno cinco, cinco cinco, cero uno, tres dos o a la extensión cuatro cuatro cero siete en horario de oficina.',
    'es-urls-001': 'Descárgalo de e jota e eme pe ele o punto com barra a ere ce hache i ve o ese barra i ene efe o ere eme e guion dos mil veintiséis punto pe de efe antes del viernes.',
    'es-emails-001': 'Escribe a de ere a punto eme a ere te i ene e zeta guion ele o pe e zeta arroba i ene ese te i te u te o guion i ene ve e ese te i ge a ce i o ene punto e ese para el dataset.',
    'es-abbrev-001': 'El Dr. García llegó a la Av. de la Constitución aproximadamente a las cinco p. m.',
    'Faltan 31 mil.': 'Faltan treinta y un mil.',
    'Son 21.000 personas y 21 euros.': 'Son veintiuna mil personas y veintiún euros.',
    'Pagó €1 el 12/03/1999 a la 1:00, con un 100 % de IVA.': 'Pagó un euro el doce de marzo de mil novecientos noventa y nueve a la una, con un cien por ciento de IVA.',
  },
  fr: {
    'fr-numbers-001': 'Le total est de mille deux cent quarante-sept articles à trente-huit virgule cinq euros pièce.',
    'fr-numbers-002': 'La population est passée de deux millions quatre cent trois mille cent dix-huit à deux millions cinq cent onze mille six habitants en une décennie.',
    'fr-dates-001': 'La réunion aura lieu le trois mars deux mille vingt-sept à neuf heures quarante-cinq.',
    'fr-currency-001': "La facture s'élève à mille quatre-vingt-dix-neuf euros quatre-vingt-dix-neuf, payable en dollars ou en yens.",
    'fr-ordinals-001': 'Il a fini premier, elle est arrivée deuxième, et ils ont partagé la troisième place.',
    'fr-phones-001': 'Appelez le plus trois trois, un, cinq cinq, cinq cinq, zéro un, trois deux ou le poste quatre quatre zéro sept pendant les heures de bureau.',
    'fr-abbrev-001': "Le Dr Martin a rejoint le Pr Lee sur l'av. de la République vers dix-sept heures.",
    'fr-urls-001': 'Téléchargez-le sur e iks e èm pé el e point com slash èf i cé hache i e èr ès slash èr a pé pé o èr té tiret deux mille vingt-six point pé dé èf avant vendredi.',
    'fr-emails-001': 'Écrivez à dé èr point èm a èr té i èn e zède tiret el o pé e zède arobase i èn ès té i té u té tiret èr e cé hache e èr cé hache e point èf èr pour obtenir le jeu de données.',
    '71, 80, 91, 200 000 et 80 000 000.': 'soixante et onze, quatre-vingts, quatre-vingt-onze, deux cent mille et quatre-vingts millions.',
    'Le 1 mai, 21 pages, la 1re et la 80e.': 'Le premier mai, vingt et une pages, la première et la quatre-vingtième.',
  },
  de: {
    'de-numbers-001': 'Die Bestellung umfasst tausendzweihundertsiebenundvierzig Artikel zu je achtunddreißig Komma fünf Euro.',
    'de-numbers-002': 'Die Bevölkerung wuchs in einem Jahrzehnt von zwei Millionen vierhundertdreitausendeinhundertachtzehn auf zwei Millionen fünfhundertelftausendsechs.',
    'de-dates-001': 'Die Besprechung ist am dritten März zweitausendsiebenundzwanzig um neun Uhr fünfundvierzig.',
    'de-currency-001': 'Die Rechnung beträgt tausendneunundneunzig Euro neunundneunzig, zahlbar in Dollar oder Yen.',
    'de-phones-001': 'Rufen Sie plus vier neun, drei null, fünf fünf fünf, null eins drei zwei oder Durchwahl vier vier null sieben während der Bürozeiten an.',
    'de-abbrev-001': 'Dr. Schmidt traf Prof. Lee in der Hauptstr. gegen ca. siebzehn Uhr.',
    'de-urls-001': 'Lade es bis Freitag von be e i es pe i e el Punkt de e Schrägstrich de a te e i e en Schrägstrich be e er i ce ha te Bindestrich zweitausendsechsundzwanzig Punkt pe de ef herunter.',
    'de-emails-001': 'Schreiben Sie an de er Punkt em a er te i en e zett Bindestrich el o pe e zett at ef o er es ce ha u en ge es i en es te i te u te Punkt de e für den Datensatz.',
    'Im Jahr 1999 kostete 1 Kilo 1,50 €.': 'Im Jahr neunzehnhundertneunundneunzig kostete ein Kilo ein Euro fünfzig.',
    'Der 2. Versuch im 19. Jahrhundert war am 1. Mai.': 'Der zweite Versuch im neunzehnten Jahrhundert war am ersten Mai.',
    'Kapitel 17. Danach 100.000 Mal um 1 Uhr.': 'Kapitel siebzehn. Danach hunderttausend Mal um ein Uhr.',
  },
  ko: {
    'ko-numbers-001': '총 주문량은 천이백사십칠 개이고 단가는 삼십팔 점 오입니다.',
    'ko-numbers-002': '인구는 십 년 동안 이백사십만 삼천백십팔 명에서 이백오십일만 천육 명으로 늘었습니다.',
    'ko-dates-001': '회의는 이천이십칠 년 삼월 삼 일 오전 아홉 시 사십오 분에 있습니다.',
    'ko-dates-002': '그녀는 천구백구십구 년 십이월 이십오 일에 태어나 이천이십 년 일월 일 일에 이사 왔습니다.',
    'ko-currency-001': '청구 금액은 백구만 구천구백구십 원이며 달러나 엔화로도 지불할 수 있습니다.',
    'ko-ordinals-001': '그는 일 등으로 들어왔고, 그녀는 이 등, 두 사람은 공동 삼 등이었습니다.',
    'ko-phones-001': '근무 시간에 공이, 오오오, 공일삼이 또는 내선 사사공칠 번으로 전화하세요.',
    'ko-abbrev-001': '김 박사는 오후 다섯 시쯤 KTX를 타고 서울역에 도착했습니다.',
    'ko-urls-001': '금요일까지 이 엑스 에이 엠 피 엘 이 점 컴 슬래시 에프 아이 엘 이 에스 슬래시 알 이 피 오 알 티 대시 이천이십육 점 피 디 에프 에서 다운로드하세요.',
    'ko-emails-001': '데이터셋은 디 알 점 케이 아이 엠 골뱅이 알 이 에스 이 에이 알 씨 에이치 대시 아이 엔 에스 티 아이 티 유 티 이 점 오 알 점 케이알 로 문의하세요.',
    '6월 10월에 20살, 3번째, 24시간, 13:00.': '유월 시월에 스무 살, 세 번째, 이십사 시간, 십삼 시.',
    '₩12,000과 100000000원, 3.14%': '만 이천 원과 일억 원, 삼 점 일사 퍼센트',
  },
  en: {
    'The 1990s and the 80s cost $5M and $2.5bn.': 'The nineteen nineties and the eighties cost five million dollars and two point five billion dollars.',
    'en-dates-001': 'The meeting is on March third, twenty twenty-seven at nine forty-five AM.',
    'en-dates-002': 'She was born on December twenty-fifth, nineteen ninety-nine and moved here on January first, twenty twenty.',
    'en-currency-001': 'The invoice is one thousand and ninety-nine dollars and ninety-nine cents, payable in euros at one thousand and twenty-three point four zero or in yen.',
    'en-phones-001': 'Call plus one, four one five, five five five, zero one three two or extension four four zero seven during office hours.',
    'en-urls-001': 'Download it from e x a m p l e dot com slash f i l e s slash r e p o r t dash two thousand and twenty-six dot p d f before Friday.',
    'en-emails-001': 'Write to d r dot m a r t i n e z dash l o p e z at r e s e a r c h dash i n s t i t u t e dot org for the dataset.',
    'en-abbrev-001': 'Dr. Smith met Prof. Lee on St. Louis Ave. at approximately five p.m.',
  },
};

for (const [lang, cases] of Object.entries(PINNED)) {
  test(`verbalize ${lang}: pinned strings`, () => {
    for (const [key, want] of Object.entries(cases)) assert.equal(verbalize(byId[key]?.text ?? key, lang), want, key);
  });
}

test('every suite utterance: no digits left, digit-free text untouched', () => {
  const URLRE = /(?:https?:\/\/|www\.)[^\s]*[^\s.,;:!?)"'»]|[\w.+-]+@[\w-]+(?:\.[\w-]+)+/g;
  for (const lang of languages) {
    for (const u of suite(lang)) {
      const out = verbalize(u.text, lang);
      const plain = u.text.replace(URLRE, '');
      // text without url/e-mail tokens and without digits stays byte for byte
      if (!/\d/.test(plain) && !URLRE.test(u.text)) assert.equal(out, u.text, u.id);
      assert.doesNotMatch(out, /\d/, u.id);
      // words that carry no digit survive, in order (url/e-mail tokens excepted: they are respelled)
      let at = 0;
      for (const w of plain.match(/(?<![\d\p{L}])\p{L}{4,}(?![\d\p{L}])/gu) ?? []) {
        at = out.indexOf(w, at);
        assert.ok(at >= 0, `${u.id}: lost ${w}`);
      }
    }
  }
});

test('digit-free input is returned byte for byte', () => {
  const s = '  Espera… ¿“sí”?\t«oui»\u00a0: ß 안녕\n';
  for (const lang of languages) assert.equal(verbalize(s, lang), s);
});

test('long input stays linear', () => {
  const long = 'El total es 1.247 unidades. '.repeat(2000);
  const t0 = performance.now();
  verbalize(long, 'es');
  assert.ok(performance.now() - t0 < 3000, `${(performance.now() - t0).toFixed(0)} ms`);
});

test('unknown language throws', () => assert.throws(() => verbalize('1', 'xx'), RangeError));

test('no digits survive arbitrary number-shaped input', () => {
  const alphabet = ['1', '2', '0', '9', '.', ',', ':', '-', '/', ' ', '+', '€', '$', '%', 'h', 'e', 'a', '월', '시', '개', '(', ')', '１', 'º'];
  let x = 7;
  const rnd = (n) => (x = (x * 48271) % 2147483647) % n;
  for (let i = 0; i < 3000; i++) {
    const s = Array.from({ length: 1 + rnd(24) }, () => alphabet[rnd(alphabet.length)]).join('');
    for (const lang of languages) assert.doesNotMatch(verbalize(s, lang), /[\d１]/, `${lang} ${JSON.stringify(s)}`);
  }
});

// ---- round trip ----
const table = (words, f = (i) => i) => Object.fromEntries(words.split(' ').map((w, i) => [w, f(i)]));

/** additive words, "hundred" multiplies the current group, scale words close it */
function parser(values, scales, { hundred = [], skip = [], overAll = [] } = {}) {
  return (text) => {
    let total = 0, group = 0;
    for (const w of text.split(/[\s,-]+/)) {
      if (w in values) group += values[w];
      else if (hundred.includes(w)) group = (group || 1) * 100;
      else if (overAll.includes(w)) { total = (total + group) * scales[w]; group = 0; } // es: "mil cuatrocientos millones"
      else if (w in scales) { total += (group || 1) * scales[w]; group = 0; }
      else assert.ok(skip.includes(w), `unreadable word "${w}" in "${text}"`);
    }
    return total + group;
  };
}

const PARSE = {
  es: parser({
    ...table('cero uno dos tres cuatro cinco seis siete ocho nueve diez once doce trece catorce quince dieciséis diecisiete dieciocho diecinueve veinte veintiuno veintidós veintitrés veinticuatro veinticinco veintiséis veintisiete veintiocho veintinueve'),
    ...table('treinta cuarenta cincuenta sesenta setenta ochenta noventa', (i) => 30 + 10 * i),
    ...table('ciento doscientos trescientos cuatrocientos quinientos seiscientos setecientos ochocientos novecientos', (i) => 100 * (i + 1)),
    cien: 100, un: 1, veintiún: 21,
  }, { mil: 1e3, millón: 1e6, millones: 1e6 }, { skip: ['y'], overAll: ['millón', 'millones'] }),
  fr: (text) => parser({
    ...table('zéro un deux trois quatre cinq six sept huit neuf dix onze douze treize quatorze quinze seize'),
    ...table('vingt trente quarante cinquante soixante', (i) => 20 + 10 * i), vingts: 20, quatrevingt: 80,
  }, { mille: 1e3, million: 1e6, millions: 1e6, milliard: 1e9, milliards: 1e9 }, { hundred: ['cent', 'cents'], skip: ['et'] })(
    text.replace(/quatre-vingts?/g, 'quatrevingt')),
  de: (text) => {
    const ones = table('null eins zwei drei vier fünf sechs sieben acht neun zehn elf zwölf dreizehn vierzehn fünfzehn sechzehn siebzehn achtzehn neunzehn');
    const tens = table('zwanzig dreißig vierzig fünfzig sechzig siebzig achtzig neunzig', (i) => 20 + 10 * i);
    const one = (w) => (w === 'ein' || w === 'eine' ? 1 : ones[w] ?? tens[w]);
    const compound = (w) => {
      if (!w) return 0;
      for (const [sep, m] of [['tausend', 1000], ['hundert', 100]]) {
        const i = w.indexOf(sep);
        if (i >= 0) return (compound(w.slice(0, i)) || 1) * m + compound(w.slice(i + sep.length));
      }
      if (one(w) !== undefined) return one(w);
      const [a, b] = w.split('und');
      assert.ok(one(a) !== undefined && b in tens, `unreadable "${w}"`);
      return one(a) + tens[b];
    };
    let total = 0, pending = 0;
    for (const w of text.split(' ')) {
      const scale = /^Million(en)?$/.test(w) ? 1e6 : /^Milliarden?$/.test(w) ? 1e9 : 0;
      if (scale) { total += pending * scale; pending = 0; } else pending = compound(w);
    }
    return total + pending;
  },
  ko: (text) => {
    const digit = table('영 일 이 삼 사 오 육 칠 팔 구'.trim());
    const small = { 십: 10, 백: 100, 천: 1000 }, big = { 만: 1e4, 억: 1e8, 조: 1e12 };
    let total = 0, group = 0, d = 0;
    for (const c of text.replace(/ /g, '')) {
      if (c in digit) d = digit[c];
      else if (c in small) { group += (d || 1) * small[c]; d = 0; }
      else { assert.ok(c in big, `unreadable ${c}`); total += (group + d || 1) * big[c]; group = 0; d = 0; }
    }
    return total + group + d;
  },
  en: parser({
    ...table('zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen'),
    ...table('twenty thirty forty fifty sixty seventy eighty ninety', (i) => 20 + 10 * i),
  }, { thousand: 1e3, million: 1e6, billion: 1e9 }, { hundred: ['hundred'], skip: ['and'] }),
};

test('round trip: words read back to the same cardinal', () => {
  const ns = Array.from({ length: 1101 }, (_, i) => i);
  let x = 12345;
  for (let i = 0; i < 4000; i++) {
    x = (x * 48271) % 2147483647;
    ns.push(x % [1e4, 1e5, 1e6, 1e7, 2147483647][i % 5]);
  }
  for (const lang of languages) {
    for (const n of ns) assert.equal(PARSE[lang](verbalize(String(n), lang)), n, `${lang} ${n}: ${verbalize(String(n), lang)}`);
  }
});

test('round trip: locale grouping reads the same as plain digits', () => {
  const sep = { es: '.', de: '.', fr: ' ', ko: ',', en: ',' };
  for (const lang of languages) {
    for (const n of [1247, 20000, 999999, 2403118, 1000000000]) {
      const grouped = String(n).replace(/\B(?=(\d{3})+$)/g, sep[lang]);
      assert.equal(PARSE[lang](verbalize(grouped, lang)), n, `${lang} ${grouped}`);
    }
  }
});

test('built output matches the source on every suite utterance and pinned case', async (t) => {
  const dir = mkdtempSync(join(tmpdir(), 'verbalize-'));
  t.after(() => rmSync(dir, { recursive: true, force: true }));
  build(dir);
  const built = await import(pathToFileURL(join(dir, 'verbalize/index.mjs')));
  for (const lang of languages) {
    for (const text of [...suite(lang).map((u) => u.text), ...Object.keys(PINNED[lang]).filter((k) => !byId[k])]) {
      assert.equal(built.verbalize(text, lang), verbalize(text, lang), text);
    }
  }
});
