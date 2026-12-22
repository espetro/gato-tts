// Headless Chrome tests: Cache API persistence, SIMD/threads variant selection, streaming. Needs Chrome + python-made probe.
import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import { execFileSync } from 'node:child_process';

const probe = new URL('../../parity/out/probe.json', import.meta.url).pathname;
const chrome = '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome';
const skip = !fs.existsSync(probe) || !fs.existsSync(chrome);
const run = (iso) => JSON.parse(execFileSync('node', ['test/browser_run.mjs', probe, `/tmp/tts-browser-${iso ? 'iso' : 'plain'}`, '--max', '3', ...(iso ? ['--isolated'] : [])], { encoding: 'utf8' }));

test('non-isolated: single thread, cache persisted and reused', { skip }, () => {
  const r = run(false);
  assert.equal(r.isolated, false); assert.equal(r.variant.threads, 1); assert.equal(r.variant.simd, true);
  assert.equal(r.coldFromCache, false); assert.equal(r.warmFromCache, true); assert.equal(r.warmNetworkHits, 0);
  assert.equal(r.cacheKeys.length, 2); assert.ok(r.rtf < 1);
});
test('cross-origin isolated: multi-thread variant selected', { skip }, () => {
  const r = run(true);
  assert.equal(r.isolated, true); assert.ok(r.variant.threads > 1); assert.ok(r.rtf < 1);
});
