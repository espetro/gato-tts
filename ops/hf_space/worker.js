// Downloads the runtimes and models, turns text into phonemes and runs the model, off the main thread.
const ORT = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.31.1/dist/";
const PYODIDE = "https://cdn.jsdelivr.net/pyodide/v0.29.5/full/";
// url: [sha384, bytes]. Change a version and its hashes together.
const RUNTIME = {
  [ORT + "ort.wasm.bundle.min.mjs"]: ["6BIdAwCg9wGA2hDYLN3zCVAyr+OTK4s2qFUOqXyyOMHOmbTE+W9CyVIpApOKhHN8", 77024],
  [ORT + "ort-wasm-simd-threaded.wasm"]: ["bQJgW/bZhNOlc9KU45Zu0dyd0EFfNpkOZjfHyH/90dkZQSBBGkFTsAJaabSyYA4Z", 14848852],
  [PYODIDE + "pyodide.mjs"]: ["Rz62KUV65z4NpF1FvF14JmZUtlMVytKj4v6lLxOOgGRZD8rtkKXR2VuR++5m0Bbt", 17616],
  [PYODIDE + "pyodide.asm.js"]: ["8mBRd9rjeP9blbPmWuCum2qq484+GPVFDSaebLOh+ryUrQZz9SJ4v2dh4STKX9Jo", 1074322],
  [PYODIDE + "pyodide.asm.wasm"]: ["8LoW84uYNGn2avpfQNVvzVXqylKrFwJgbBNJ87g6D5Ud+8bzAJzOV38jQkOpVBq7", 8647684],
  [PYODIDE + "python_stdlib.zip"]: ["qFTVfVvRHvt1V/9yXR9tJ0uAKF7men+qhxh13+YPQPYWYMAq4dKaaL6N+/DIo4gR", 2424003],
  [PYODIDE + "pyodide-lock.json"]: ["xDHcZeNLjl7+brzrlYDRbrxe3I9kROtVuWNljcqvsUtLl47M+jg2UGQ13S7KV5Xc", 122027],
};
const MODEL_BYTES = 5_100_000; // about what one language's files weigh, for the progress bar
const RATE = 24000, FRAME = 600, PAUSE = 3600;

const network = self.fetch.bind(self);
let onBytes = () => {};

// Bytes of a URL whose content never changes: from the cache if there, checked against its hash.
async function get(url) {
  let cache = null;
  try { cache = await caches.open("gato-tts-v1"); } catch { /* private windows may refuse */ }
  const hash = RUNTIME[url]?.[0];
  const matches = async (bytes) => !hash ||
    btoa(String.fromCharCode(...new Uint8Array(await crypto.subtle.digest("SHA-384", bytes)))) === hash;
  const hit = await cache?.match(url);
  if (hit) {
    const bytes = await hit.arrayBuffer();
    if (await matches(bytes)) { onBytes(bytes.byteLength); return bytes; }
    await cache.delete(url);
  }
  const response = await network(url);
  if (!response.ok) throw new Error(`${response.status} while fetching ${url.split("/").pop()}`);
  const chunks = [];
  const reader = response.body.getReader();
  for (let r = await reader.read(); !r.done; r = await reader.read()) {
    chunks.push(r.value);
    onBytes(r.value.length);
  }
  const bytes = await new Blob(chunks).arrayBuffer();
  if (!(await matches(bytes))) throw new Error(`${url.split("/").pop()} does not match its hash`);
  try { await cache?.put(url, new Response(bytes)); } catch { /* no room: fetch again next time */ }
  return bytes;
}

const importBytes = async (bytes) => {
  const url = URL.createObjectURL(new Blob([bytes], { type: "text/javascript" }));
  try { return await import(url); } finally { URL.revokeObjectURL(url); }
};

let runtime = null;
function loadRuntime() {
  runtime ??= (async () => {
    const urls = Object.keys(RUNTIME);
    const files = Object.fromEntries(await Promise.all(urls.map(async (u) => [u, await get(u)])));
    const ort = await importBytes(files[ORT + "ort.wasm.bundle.min.mjs"]);
    ort.env.wasm.numThreads = 1;
    ort.env.wasm.wasmBinary = files[ORT + "ort-wasm-simd-threaded.wasm"];
    // Pyodide fetches its own files: hand it the checked copies.
    self.fetch = (input, init) => {
      const url = String(input?.url ?? input);
      if (!files[url]) return network(input, init);
      const type = url.endsWith(".wasm") ? "application/wasm" : url.endsWith(".json") ? "application/json" : "application/zip";
      return Promise.resolve(new Response(files[url], { headers: { "Content-Type": type } }));
    };
    await importBytes(files[PYODIDE + "pyodide.asm.js"]); // defines the loader, so Pyodide does not import it itself
    const { loadPyodide } = await importBytes(files[PYODIDE + "pyodide.mjs"]);
    const python = await loadPyodide({ indexURL: PYODIDE });
    const glue = await network("glue.py");
    if (!glue.ok) throw new Error(`${glue.status} while fetching glue.py`);
    python.FS.mkdirTree("/gato");
    python.FS.writeFile("/gato/glue.py", await glue.text());
    python.runPython("import sys; sys.path.insert(0, '/gato'); sys.dont_write_bytecode = True");
    return { ort, python, glue: python.pyimport("glue") };
  })();
  runtime.catch(() => { runtime = null; self.fetch = network; });
  return runtime;
}

// The entries of an .npz (a zip of .npy files) as {name: {data: Float32Array, shape}}.
async function readNpz(buffer) {
  const view = new DataView(buffer), text = new TextDecoder();
  let end = buffer.byteLength - 22;
  while (end >= 0 && view.getUint32(end, true) !== 0x06054b50) end--;
  if (end < 0) throw new Error("voices.npz is not a zip file");
  const arrays = {};
  let at = view.getUint32(end + 16, true);
  for (let i = view.getUint16(end + 10, true); i > 0; i--) {
    const method = view.getUint16(at + 10, true), size = view.getUint32(at + 20, true);
    const nameLength = view.getUint16(at + 28, true), local = view.getUint32(at + 42, true);
    const name = text.decode(new Uint8Array(buffer, at + 46, nameLength));
    at += 46 + nameLength + view.getUint16(at + 30, true) + view.getUint16(at + 32, true);
    const start = local + 30 + view.getUint16(local + 26, true) + view.getUint16(local + 28, true);
    let npy = buffer.slice(start, start + size);
    if (method === 8) {
      npy = await new Response(new Blob([npy]).stream().pipeThrough(new DecompressionStream("deflate-raw"))).arrayBuffer();
    } else if (method !== 0) throw new Error("voices.npz uses an unknown compression");
    const head = new DataView(npy), wide = head.getUint8(6) > 1;
    const body = (wide ? 12 : 10) + (wide ? head.getUint32(8, true) : head.getUint16(8, true));
    const header = text.decode(new Uint8Array(npy, 0, body));
    const type = header.match(/'descr': '([^']+)'/)[1];
    const Type = { "<f4": Float32Array, "<f8": Float64Array }[type];
    if (!Type || /'fortran_order': True/.test(header)) throw new Error(`voices.npz holds ${type}, which this page cannot read`);
    const shape = header.match(/'shape': \(([^)]*)\)/)[1].split(",").filter((s) => s.trim()).map(Number);
    arrays[name.replace(/\.npy$/, "")] = { data: Float32Array.from(new Type(npy.slice(body))), shape };
  }
  return arrays;
}

const languages = {};
function loadLanguage(lang) {
  languages[lang.code] ??= (async () => {
    const total = MODEL_BYTES + (runtime ? 0 : Object.values(RUNTIME).reduce((sum, [, size]) => sum + size, 0));
    let done = 0, shown = -1;
    onBytes = (n) => {
      done += n;
      const percent = Math.min(99, Math.floor((100 * done) / total));
      if (percent !== shown) postMessage({ type: "progress", code: lang.code, percent: (shown = percent) });
    };
    const file = (path) => get(`https://huggingface.co/${lang.repo}/resolve/${lang.revision}/${path}`);
    const paths = ["model.onnx", "model.json", "voices.npz", "g2p/phonemes.py", `g2p/ipa_${lang.code}.py`];
    const [engine, ...files] = await Promise.all([loadRuntime(), ...paths.map(file)]);
    const [model, info, voices, phonemes, converter] = files;
    const { ort, python, glue } = engine;
    python.FS.mkdirTree(`/gato/${lang.code}/g2p`);
    python.FS.writeFile(`/gato/${lang.code}/g2p/phonemes.py`, new Uint8Array(phonemes));
    python.FS.writeFile(`/gato/${lang.code}/g2p/ipa_${lang.code}.py`, new Uint8Array(converter));
    glue.load(lang.code);
    const session = await ort.InferenceSession.create(new Uint8Array(model), { executionProviders: ["wasm"] });
    const vocab = JSON.stringify(JSON.parse(new TextDecoder().decode(info)).vocab);
    return { ort, glue, session, vocab, voices: await readNpz(voices) };
  })();
  languages[lang.code].catch(() => delete languages[lang.code]);
  return languages[lang.code];
}

async function speak({ lang, voice, text, speed }) {
  const { ort, glue, session, vocab, voices } = await loadLanguage(lang);
  const start = performance.now();
  const plan = JSON.parse(glue.plan(lang.code, lang.name, vocab, text));
  if (plan.error) return { error: plan.error };
  const style = voices[voice];
  const pieces = [];
  for (const ids of plan.parts) {
    const out = await session.run({
      input_ids: new ort.Tensor("int64", BigInt64Array.from(ids, BigInt), [1, ids.length]),
      style: new ort.Tensor("float32", style.data, [1, ...style.shape]),
      speed: new ort.Tensor("float32", Float32Array.of(speed), [1]),
    });
    const [x, d] = session.outputNames.map((name) => out[name].data);
    const silence = Math.max(0, Number(d[d.length - 1]) - 1) * FRAME; // the trailing silence
    if (pieces.length) pieces.push(new Float32Array(PAUSE));
    pieces.push(Float32Array.from(x.subarray(0, Math.max(0, x.length - silence)), (v) => Math.min(1, Math.max(-1, v))));
  }
  const samples = new Int16Array(pieces.reduce((n, p) => n + p.length, 0));
  let at = 0;
  for (const piece of pieces) for (const v of piece) samples[at++] = v * 32767;
  return { samples, rate: RATE, ipa: plan.ipa, warning: plan.warning, took: (performance.now() - start) / 1000 };
}

// One message at a time would block loading behind speaking; loads run freely, speech is queued.
let queue = Promise.resolve();
onmessage = ({ data }) => {
  const { type, id, lang } = data;
  if (type === "load") {
    loadLanguage(lang).then(
      () => postMessage({ type: "ready", code: lang.code }),
      (error) => postMessage({ type: "failed", code: lang.code, message: String(error.message ?? error) }));
    return;
  }
  queue = queue.then(() => speak(data)).then(
    (result) => postMessage({ type: "result", id, ...result }, result.samples ? [result.samples.buffer] : []),
    (error) => postMessage({ type: "result", id, error: `Something went wrong: ${error.message ?? error}` }));
};
