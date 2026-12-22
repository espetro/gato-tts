// Run the REAL kitten int8/int4 ONNX in ort-web WASM on fixed feeds and dump
// the waveform + durations, for stock-vs-web audio comparison.
// usage: node run_real.mjs <model.onnx> <voice.tvp> <feeds.json> <out_prefix> [opt] [threads]
import fs from 'node:fs';
import * as ort from 'onnxruntime-web';
import { KittenRuntime, parseVoice } from './src/core.mjs';

const [, , modelPath, voicePath, feedsPath, outPrefix, opt = 'all', threads = '1'] = process.argv;
ort.env.wasm.numThreads = Number(threads);

const feeds = JSON.parse(fs.readFileSync(feedsPath, 'utf8'));
const voice = parseVoice(new Uint8Array(fs.readFileSync(voicePath)));
const row = Math.min(feeds.tokens.length - 1, voice.rows - 1);
const style = voice.data.slice(row * voice.dim, (row + 1) * voice.dim);

const session = await ort.InferenceSession.create(fs.readFileSync(modelPath), {
  executionProviders: ['wasm'],
  graphOptimizationLevel: opt,
});
const rt = new KittenRuntime(ort, session, { rows: voice.rows, dim: voice.dim, data: voice.data });

const tokens = feeds.tokens;
const t = {
  input_ids: new ort.Tensor('int64', BigInt64Array.from(tokens, BigInt), [1, tokens.length]),
  style: new ort.Tensor('float32', style, [1, voice.dim]),
  speed: new ort.Tensor('float32', Float32Array.of(1), [1]),
};
const res = await session.run(t);
fs.writeFileSync(outPrefix + '.wave.f32', Buffer.from(res.waveform.data.buffer, res.waveform.data.byteOffset, res.waveform.data.byteLength));
fs.writeFileSync(outPrefix + '.dur.i64', Buffer.from(res.durations.data.buffer, res.durations.data.byteOffset, res.durations.data.byteLength));
fs.writeFileSync(outPrefix + '.json', JSON.stringify({ n: res.waveform.data.length, dims: res.waveform.dims }));
console.log('waveform', res.waveform.data.length, 'samples ->', outPrefix);
