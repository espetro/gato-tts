import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import * as ort from 'onnxruntime-web';
import { KittenRuntime, parseVoice, isSilent, joinChunks, GAP_SAMPLES, f16ToF32 } from '../src/core.mjs';
import { detectVariant } from '../src/variant.mjs';
import { fetchCached } from '../src/fetch-cache.mjs';

const art = new URL('../../artifacts/', import.meta.url).pathname;
const have = fs.existsSync(art + 'kitten_tts_2_pico_en_int4.onnx') && fs.existsSync(art + 'voice_eleanor_en.fp32.tvp');

test('f16 decode', () => { assert.equal(f16ToF32(0x3c00), 1); assert.equal(f16ToF32(0xc000), -2); assert.equal(f16ToF32(0), 0); });
test('isSilent', () => { assert.ok(isSilent(new Float32Array(10))); assert.ok(isSilent(Float32Array.of(0, NaN))); assert.ok(!isSilent(Float32Array.of(0, 0.1))); });
test('joinChunks inserts 0.15 s gaps', () => { const j = joinChunks([new Float32Array(10).fill(1), new Float32Array(5).fill(1)]); assert.equal(j.length, 15 + GAP_SAMPLES); assert.equal(j[10], 0); });
test('bad voice magic rejected', () => { assert.throws(() => parseVoice(new Uint8Array(16))); });
test('variant: SIMD present in node, threads 1 without isolation', () => {
  const v = detectVariant({ crossOriginIsolated: false, navigator: { hardwareConcurrency: 8 } });
  assert.equal(v.simd, true); assert.equal(v.threads, 1);
  assert.equal(detectVariant({ crossOriginIsolated: true, navigator: { hardwareConcurrency: 8 } }).threads, 4);
});
test('fetchCached streams, persists, then serves from cache', async () => {
  const store = new Map();
  const fake = { open: async () => ({ match: async (u) => store.get(u), put: async (u, r) => store.set(u, r) }) };
  const body = new Uint8Array(200000).map((_, i) => i % 251);
  const realFetch = globalThis.fetch; let calls = 0;
  globalThis.fetch = async () => { calls++; return new Response(body, { headers: { 'content-length': String(body.length) } }); };
  try {
    const progress = [];
    const a = await fetchCached('http://x/model', { cacheStore: fake, onProgress: (p) => progress.push(p) });
    const b = await fetchCached('http://x/model', { cacheStore: fake });
    assert.deepEqual(a, body); assert.deepEqual(b, body); assert.equal(calls, 1);
    assert.ok(progress.length >= 1 && progress.at(-1).loaded === body.length && !progress.at(-1).fromCache);
  } finally { globalThis.fetch = realFetch; }
});
test('int4 pico runs in WASM and streams finite, non-silent chunks', { skip: !have }, async () => {
  const rt = await KittenRuntime.create(ort, fs.readFileSync(art + 'kitten_tts_2_pico_en_int4.onnx'), fs.readFileSync(art + 'voice_eleanor_en.fp32.tvp'));
  const chunks = [[0, 50, 51, 52, 53, 54, 10, 0], [0, 55, 56, 57, 58, 59, 60, 10, 0]];
  let n = 0;
  for await (const pcm of rt.stream(chunks)) { n++; assert.ok(pcm.length > 2000); assert.ok(!isSilent(pcm)); assert.ok(pcm.every((v) => Math.abs(v) <= 1)); }
  assert.equal(n, 2);
});
