// Module WebWorker. Protocol:
//   -> {type:'init', ortUrl, wasmBase, modelUrl, voiceUrl}   <- {type:'ready', variant, bytes, initMs, fromCache}
//   init may add g2pUrl (g2p_en.bin): enables text input.  <- ready also carries g2pMs
//   -> {type:'synth', id, text}  (needs g2pUrl)  or  {type:'synth', id, chunks:[[tok...]...]}  <- {type:'chunk', id, index, pcm(Float32Array, transferred), t}* , {type:'done', id, totalMs}
import { KittenRuntime } from './core.mjs';
import { detectVariant } from './variant.mjs';
import { fetchCached } from './fetch-cache.mjs';
import { loadPacked } from './g2p/lexdata.mjs';
import { EnglishFrontend } from './g2p/frontend.mjs';

let rt = null; let fe = null;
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
      let g2pMs = null;
      if (m.g2pUrl) {
        const tg = performance.now();
        const buf = await fetchCached(m.g2pUrl, { onProgress: prog });
        fe = new EnglishFrontend(loadPacked(buf)); bytes.g2p = buf.length; g2pMs = performance.now() - tg;
      }
      self.postMessage({ type: 'ready', variant, g2pMs, bytes: { model: model.length, voice: voice.length, ...(bytes.g2p ? { g2p: bytes.g2p } : {}) }, fromCache, initMs: performance.now() - t0 });
    } else if (m.type === 'synth') {
      const t0 = performance.now(); let i = 0;
      let chunks = m.chunks;
      if (m.text != null) {
        if (!fe) throw new Error('text input needs g2pUrl at init');
        chunks = fe.chunks(m.text);
      }
      for await (const pcm of rt.stream(chunks)) {
        self.postMessage({ type: 'chunk', id: m.id, index: i++, pcm, t: performance.now() - t0 }, [pcm.buffer]);
      }
      self.postMessage({ type: 'done', id: m.id, totalMs: performance.now() - t0 });
    }
  } catch (e) { self.postMessage({ type: 'error', id: m.id, message: String(e && e.stack || e) }); }
};
