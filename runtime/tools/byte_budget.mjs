// Exact byte budget of what the browser worker loads: raw, gzip -9, brotli q11. usage: node tools/byte_budget.mjs
import fs from 'node:fs';
import zlib from 'node:zlib';
const D = new URL('../web/node_modules/onnxruntime-web/dist/', import.meta.url).pathname;
const S = new URL('../web/src/', import.meta.url).pathname;
const A = new URL('../artifacts/', import.meta.url).pathname;
const rows = [
  ['ORT wasm binary (ort-wasm-simd-threaded.wasm)', D + 'ort-wasm-simd-threaded.wasm', 'runtime'],
  ['ORT wasm glue (ort-wasm-simd-threaded.mjs)', D + 'ort-wasm-simd-threaded.mjs', 'runtime'],
  ['ORT JS API bundle (ort.wasm.min.mjs)', D + 'ort.wasm.min.mjs', 'runtime'],
  ...['core.mjs', 'variant.mjs', 'fetch-cache.mjs', 'worker.mjs'].map((f) => ['own ' + f, S + f, 'runtime']),
  ['model int4 (kitten_tts_2_pico_en_int4.onnx)', A + 'kitten_tts_2_pico_en_int4.onnx', 'model'],
  ['voice Eleanor fp16 (TVP1)', A + 'voice_eleanor_en.fp16.tvp', 'voice'],
  ['voice Eleanor fp32 (TVP2)', A + 'voice_eleanor_en.fp32.tvp', 'voice'],
  ['(ref) model int8', A + 'kitten_tts_2_pico_en.onnx', 'ref'],
];
const out = rows.map(([name, p, kind]) => { const b = fs.readFileSync(p); return { name, kind, raw: b.length, gzip: zlib.gzipSync(b, { level: 9 }).length, br: zlib.brotliCompressSync(b, { params: { [zlib.constants.BROTLI_PARAM_QUALITY]: 11, [zlib.constants.BROTLI_PARAM_SIZE_HINT]: b.length } }).length }; });
const sum = (pred, k) => out.filter(pred).reduce((a, r) => a + r[k], 0);
const fmt = (n) => n.toLocaleString('en-US');
console.log('| artifact | raw bytes | gzip -9 | brotli q11 |\n|---|---:|---:|---:|');
for (const r of out) console.log(`| ${r.name} | ${fmt(r.raw)} | ${fmt(r.gzip)} | ${fmt(r.br)} |`);
const tot = (voice) => (k) => sum((r) => r.kind === 'runtime' || r.name === 'model int4 (kitten_tts_2_pico_en_int4.onnx)' || r.name === voice, k);
for (const [label, v] of [['fp16', 'voice Eleanor fp16 (TVP1)'], ['fp32', 'voice Eleanor fp32 (TVP2)']]) {
  console.log(`| **TOTAL stock ORT + int4 + ${label} voice** | ${fmt(tot(v)('raw'))} | ${fmt(tot(v)('gzip'))} | ${fmt(tot(v)('br'))} |`);
}
console.log('limit: 10 MB = 10,000,000 (decimal) / 10,485,760 (MiB)');
