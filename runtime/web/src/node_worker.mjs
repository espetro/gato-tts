// Headless node driver around the same core the browser worker uses.
// usage: node node_worker.mjs <model.onnx> <voice.tvp> [threads] [g2p_en.bin]
// with g2p_en.bin a request may carry {id, text} instead of chunks
// stdin JSONL {id, chunks:[[tok]...]} -> stdout JSONL {id, chunks:[{b64, n}], first_ms, total_ms}
import fs from 'node:fs';
import readline from 'node:readline';
import * as ort from 'onnxruntime-web';
import { KittenRuntime } from './core.mjs';
import { loadPacked } from './g2p/lexdata.mjs';
import { EnglishFrontend } from './g2p/frontend.mjs';

const [, , modelPath, voicePath, threads = '1', g2pPath] = process.argv;
ort.env.wasm.numThreads = Number(threads);
const rt = await KittenRuntime.create(ort, fs.readFileSync(modelPath), fs.readFileSync(voicePath));
const fe = g2pPath ? new EnglishFrontend(loadPacked(fs.readFileSync(g2pPath))) : null;
process.stdout.write(JSON.stringify({ ready: true, text: !!fe }) + '\n');
const rl = readline.createInterface({ input: process.stdin });
for await (const line of rl) {
  if (!line.trim()) continue;
  const req = JSON.parse(line);
  const t0 = performance.now(); let first = null; const chunks = [];
  for await (const pcm of rt.stream(req.text != null ? fe.chunks(req.text) : req.chunks, { speed: req.speed ?? 1 })) {
    first ??= performance.now() - t0;
    chunks.push({ n: pcm.length, b64: Buffer.from(pcm.buffer, pcm.byteOffset, pcm.byteLength).toString('base64') });
  }
  process.stdout.write(JSON.stringify({ id: req.id, chunks, first_ms: first, total_ms: performance.now() - t0 }) + '\n');
}
