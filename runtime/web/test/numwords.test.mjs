import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { cardinal, ordinal, year, decimal } from '../src/g2p/numwords.mjs';
const fx = JSON.parse(readFileSync(new URL('./fixtures/num2words.json', import.meta.url)));
for (const [name, fn] of [['card', cardinal], ['ord', ordinal], ['year', (k) => year(Number(k))]]) {
  test(`numwords ${name} matches python reference fixtures`, () => {
    const bad = Object.entries(fx[name]).filter(([k, v]) => fn(k) !== v);
    assert.deepEqual(bad.slice(0, 5), [], `${bad.length} mismatches of ${Object.keys(fx[name]).length}`);
  });
}
test('numwords float', () => {
  for (const [k, v] of Object.entries(fx.float)) assert.equal(decimal(k), v, k);
});
