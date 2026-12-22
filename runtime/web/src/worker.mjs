// Module WebWorker. Protocol:
//   -> {type:'init', ortUrl, wasmBase, modelUrl, voiceUrl}   <- {type:'ready', variant, bytes, initMs, fromCache}
//   -> {type:'synth', id, chunks:[[tok...]...]}  <- {type:'chunk', id, index, pcm(Float32Array, transferred), t}* , {type:'done', id, totalMs}
import { KittenRuntime } from './core.mjs';
import { detectVariant } from './variant.mjs';
import { fetchCached } from './fetch-cache.mjs';

let rt = null;
self.onmessage = async ({ data: m }) => {
  try {
    if (m.type === 'init') {
      const t0 = performance.now();
      const variant = detectVariant(self);
      if (!variant.supported) throw new Error(variant.reason);
      const ort = await import(m.ortUrl);
      ort.env.wasm.wasmPaths = m.wasmBase;
      ort.env.wasm.numThreads = variant.threads;
      let fromCache = true; const bytes = {};
      const prog = (p) => { if (!p.fromCache) fromCache = false; bytes[p.url] = p.loaded; };
      const [model, voice] = await Promise.all([
        fetchCached(m.modelUrl, { onProgress: prog }), fetchCached(m.voiceUrl, { onProgress: prog })]);
      rt = await KittenRuntime.create(ort, model, voice);
      self.postMessage({ type: 'ready', variant, bytes: { model: model.length, voice: voice.length }, fromCache, initMs: performance.now() - t0 });
    } else if (m.type === 'synth') {
      const t0 = performance.now(); let i = 0;
      for await (const pcm of rt.stream(m.chunks)) {
        self.postMessage({ type: 'chunk', id: m.id, index: i++, pcm, t: performance.now() - t0 }, [pcm.buffer]);
      }
      self.postMessage({ type: 'done', id: m.id, totalMs: performance.now() - t0 });
    }
  } catch (e) { self.postMessage({ type: 'error', id: m.id, message: String(e && e.stack || e) }); }
};
