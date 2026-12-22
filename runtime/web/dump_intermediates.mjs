// Dump every intermediate tensor of the instrumented kitten graph under
// onnxruntime-web WASM, in the same manifest+raw-bin format as dump_stock.py.
// usage: node dump_intermediates.mjs <model.onnx> <feeds.json> <out_dir> [opt] [threads]
import fs from 'node:fs';
import path from 'node:path';
import * as ort from 'onnxruntime-web';

const [, , modelPath, feedsPath, outDir, opt = 'disabled', threads = '1'] = process.argv;
ort.env.wasm.numThreads = Number(threads);
ort.env.wasm.simd = true;

const feeds = JSON.parse(fs.readFileSync(feedsPath, 'utf8'));
// feeds.json contract (written by dump_stock.py):
//   { tokens: int[], style: float32[dim], speed: number }

const session = await ort.InferenceSession.create(fs.readFileSync(modelPath), {
  executionProviders: ['wasm'],
  graphOptimizationLevel: opt,
});

const tensors = {
  input_ids: new ort.Tensor('int64', BigInt64Array.from(feeds.tokens, BigInt), [1, feeds.tokens.length]),
  style: new ort.Tensor('float32', Float32Array.from(feeds.style), [1, feeds.style.length]),
  speed: new ort.Tensor('float32', Float32Array.of(feeds.speed ?? 1), [1]),
};

const res = await session.run(tensors);

const tdir = path.join(outDir, 'tensors');
fs.mkdirSync(tdir, { recursive: true });
const manifest = {};
let idx = 0;
for (const [name, t] of Object.entries(res)) {
  const dt = t.type;
  const bytes = Buffer.from(t.data.buffer, t.data.byteOffset, t.data.byteLength);
  // index prefix: APFS is case-insensitive, so sanitized names can collide
  const fname = `${String(idx++).padStart(5, '0')}_${name.replace(/[^A-Za-z0-9_.-]/g, '_')}.bin`;
  fs.writeFileSync(path.join(tdir, fname), bytes);
  manifest[name] = { file: fname, dtype: dt, shape: t.dims, nbytes: t.data.byteLength };
}
fs.writeFileSync(path.join(outDir, 'manifest.json'), JSON.stringify(manifest));
fs.writeFileSync(path.join(outDir, 'feeds.json'), JSON.stringify({ copied_from: feedsPath }));
console.log(`${Object.keys(manifest).length} tensors -> ${outDir}`);
