// Korean arm of the verbalized-teacher probe: raw -> verbalized mapping for
// every digit-bearing utterance in eval/ttseval/suites/hardtext-ko.jsonl.
// urls/emails/codemix are skipped on purpose: verbalize() is the identity on
// them (no digits, or ://@ tokens it leaves alone), so raw == verb.
// Usage: node verbalize_map_ko.mjs <distDir> <outJson>
import { readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { pathToFileURL } from 'node:url';

const [distDir, outPath] = process.argv.slice(2);
const { verbalize } = await import(pathToFileURL(join(distDir, 'verbalize/index.mjs')).href);

const IDS = [
  'ko-numbers-001', 'ko-numbers-002',
  'ko-dates-001', 'ko-dates-002',
  'ko-currency-001', 'ko-ordinals-001', 'ko-phones-001',
];

const file = new URL('../../../eval/ttseval/suites/hardtext-ko.jsonl', import.meta.url);
const rows = [];
for (const id of IDS) {
  const line = readFileSync(file, 'utf8').split('\n').find((l) => l.includes(`"${id}"`));
  const u = JSON.parse(line);
  const v = verbalize(u.text, 'ko');
  rows.push({ id, lang: 'ko', category: u.category, reference: u.text, verbalized: v });
}
writeFileSync(outPath, JSON.stringify(rows, null, 2) + '\n');
for (const r of rows) {
  console.log(`--- ${r.id} (${r.category})`);
  console.log(`RAW : ${r.reference}`);
  console.log(`VERB: ${r.verbalized}`);
}
