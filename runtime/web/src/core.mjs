// Runtime-agnostic kitten-pico core: ONNX session + voice pack + post-processing.
// `ort` is injected so the same code runs in node, a window and a WebWorker.
export const SAMPLE_RATE = 24000;
export const GAP_SAMPLES = Math.round(0.15 * SAMPLE_RATE);

export function f16ToF32(h) {
  const s = (h & 0x8000) ? -1 : 1, e = (h >> 10) & 0x1f, m = h & 0x3ff;
  if (e === 0) return s * m * 2 ** -24;
  if (e === 31) return m ? NaN : s * Infinity;
  return s * (1 + m / 1024) * 2 ** (e - 15);
}

// Voice pack: magic(4) rows:u16 dim:u16 then rows*dim values LE.
// "TVP1" = fp16, "TVP2" = fp32.
export function parseVoice(bytes) {
  const dv = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  const magic = String.fromCharCode(...bytes.subarray(0, 4));
  if (magic !== 'TVP1' && magic !== 'TVP2') throw new Error('bad voice pack magic ' + magic);
  const rows = dv.getUint16(4, true), dim = dv.getUint16(6, true);
  const data = new Float32Array(rows * dim);
  if (magic === 'TVP1') for (let i = 0; i < data.length; i++) data[i] = f16ToF32(dv.getUint16(8 + 2 * i, true));
  else for (let i = 0; i < data.length; i++) data[i] = dv.getFloat32(8 + 4 * i, true);
  return { rows, dim, data };
}

// Python round(): half to even.
function roundHalfEven(x) {
  const r = Math.round(x);
  return (Math.abs(x % 1) === 0.5 && r % 2 !== 0) ? r - 1 : r;
}

// Mirrors kittenml KittenTTS2Tiny._chunk after the model call.
export function postprocess(wav, dur, keepStart) {
  const w = Float32Array.from(wav, (v) => Math.max(-1, Math.min(1, v)));
  let total = 0n;
  for (const d of dur) total += BigInt(d);
  const n = Number(total);
  const spf = Math.max(1, roundHalfEven(w.length / Math.max(n, 1)));
  const lead = keepStart ? 0 : Math.max(0, Number(dur[0]) - 1) * spf;
  const trail = Math.max(0, Number(dur[dur.length - 1]) - 1) * spf;
  let out = w;
  if (lead + trail + spf < w.length) out = w.slice(lead, trail ? w.length - trail : w.length);
  else out = w.slice();
  const f = Math.min(120, Math.floor(out.length / 8));
  for (let i = 0; i < f; i++) {
    const g = f === 1 ? 0 : i / (f - 1);
    out[i] *= g;
    out[out.length - 1 - i] *= g;
  }
  return out;
}

export class KittenRuntime {
  constructor(ort, session, voice) { this.silentRetries = 0; this.ort = ort; this.session = session; this.voice = voice; }

  static async create(ort, modelBytes, voiceBytes, sessionOptions = {}) {
    const session = await ort.InferenceSession.create(modelBytes, { executionProviders: ['wasm'], ...sessionOptions });
    return new KittenRuntime(ort, session, parseVoice(voiceBytes));
  }

  // tokens: int array incl. BOS/EOS framing, as produced by the frontend.
  async runChunk(tokens, { keepStart = true, speed = 1.0 } = {}) {
    const { ort, voice } = this;
    const row = Math.min(tokens.length - 1, voice.rows - 1);
    const style = voice.data.slice(row * voice.dim, (row + 1) * voice.dim);
    const feeds = () => ({
      input_ids: new ort.Tensor('int64', BigInt64Array.from(tokens, BigInt), [1, tokens.length]),
      style: new ort.Tensor('float32', style, [1, voice.dim]),
      speed: new ort.Tensor('float32', Float32Array.of(speed), [1]),
    });
    let out = await this.session.run(feeds());
    // One silent (all-zero / non-finite) chunk was seen once in ~280 headless browser runs under CPU load
    // (docs/research/2026-12-22-m1-runtime-slice.md). Retry once, then fail loudly.
    if (isSilent(out.waveform.data) && tokens.length > 4) {
      this.silentRetries++;
      out = await this.session.run(feeds());
      if (isSilent(out.waveform.data)) throw new Error('model produced silent output twice');
    }
    return postprocess(out.waveform.data, out.durations.data, keepStart);
  }

  // Streams one post-processed PCM chunk per token chunk (gap not included).
  async *stream(tokenChunks, opts = {}) {
    for (let i = 0; i < tokenChunks.length; i++) {
      yield await this.runChunk(tokenChunks[i], { ...opts, keepStart: i === 0 });
    }
  }

  async synthesize(tokenChunks, opts = {}) {
    const parts = [];
    for await (const w of this.stream(tokenChunks, opts)) parts.push(w);
    return joinChunks(parts);
  }
}

export function isSilent(w) {
  for (let i = 0; i < w.length; i++) { const v = w[i]; if (!Number.isFinite(v)) return true; if (v !== 0) return false; }
  return true;
}

export function joinChunks(parts) {
  if (!parts.length) return new Float32Array(0);
  const total = parts.reduce((a, p) => a + p.length, 0) + GAP_SAMPLES * (parts.length - 1);
  const out = new Float32Array(total);
  let o = 0;
  parts.forEach((p, i) => { out.set(p, o); o += p.length + (i < parts.length - 1 ? GAP_SAMPLES : 0); });
  return out;
}
