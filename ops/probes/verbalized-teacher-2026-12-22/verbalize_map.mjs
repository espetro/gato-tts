// Emit the raw -> verbalized mapping for the probe utterances.
// Usage: node verbalize_map.mjs <distDir> <outJson>
import { readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { pathToFileURL } from 'node:url';

const [distDir, outPath] = process.argv.slice(2);
const { verbalize } = await import(pathToFileURL(join(distDir, 'verbalize/index.mjs')).href);

const IDS = [
  'es-numbers-001', 'es-ordinals-001', 'es-phones-001', 'es-currency-001',
  'fr-numbers-001', 'fr-ordinals-001', 'fr-phones-001', 'fr-currency-001',
  'de-numbers-001', 'de-numbers-002', 'de-phones-001', 'de-currency-001',
];

const root = new URL('../../../eval/ttseval/suites/', import.meta.url);
const rows = [];
for (const id of IDS) {
  const lang = id.split('-')[0];
  const file = join(root.pathname, `hardtext-${lang}.jsonl`);
  const line = readFileSync(file, 'utf8').split('\n').find((l) => l.includes(`"${id}"`));
  const u = JSON.parse(line);
  const v = verbalize(u.text, lang);
  rows.push({ id, lang, category: u.category, reference: u.text, verbalized: v });
}
writeFileSync(outPath, JSON.stringify(rows, null, 2) + '\n');
for (const r of rows) {
  console.log(`--- ${r.id} (${r.category})`);
  console.log(`RAW : ${r.reference}`);
  console.log(`VERB: ${r.verbalized}`);
}
