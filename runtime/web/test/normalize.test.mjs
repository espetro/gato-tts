import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { normalize } from '../src/g2p/normalize.mjs';
const fx = JSON.parse(readFileSync(new URL('./fixtures/normalize.json', import.meta.url)));
test('normalize equals the python reference tts_norm on fixtures', () => {
  const bad = fx.filter((c) => normalize(c.text) !== c.norm).map((c) => ({ in: c.text, got: normalize(c.text), want: c.norm }));
  assert.deepEqual(bad, [], `${bad.length}/${fx.length} differ`);
});
