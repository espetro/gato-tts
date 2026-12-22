// Dump [n, spoken form] pairs from the TS verbalizer for the v5 round-trip tests.
// Run from a clean checkout of runtime/web/src/verbalize: node scripts/dump_number_fixtures.mjs
import { gzipSync } from 'node:zlib';
import { writeFileSync } from 'node:fs';
import { cardinal as es } from '../runtime/web/src/verbalize/es.ts';
import { cardinal as fr } from '../runtime/web/src/verbalize/fr.ts';
import { cardinal as de } from '../runtime/web/src/verbalize/de.ts';
import { sino as ko } from '../runtime/web/src/verbalize/ko.ts';

const ns = Array.from({ length: 10001 }, (_, i) => i);
// deterministic sample of the range up to 10^9
for (let i = 1, x = 12345; i <= 3000; i++) {
  x = (x * 48271) % 2147483647;
  ns.push(10001 + (x % (i % 3 === 0 ? 1e6 : 999989999)));
}
ns.push(21000, 100000, 200000, 1000000, 1000001, 2000000, 2403118, 2511006, 21000000, 100000000, 999999999);
for (const [lang, fn] of Object.entries({ es, fr, de, ko })) {
  const rows = ns.map((n) => [n, fn(BigInt(n))]);
  writeFileSync(`eval/tests/fixtures/numbers-${lang}.json.gz`, gzipSync(JSON.stringify(rows), { level: 9 }));
}
