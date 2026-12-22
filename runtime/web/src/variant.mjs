// SIMD / threading variant selection. onnxruntime-web >= 1.2x ships only SIMD
// builds (ort-wasm-simd-threaded.*), so "no SIMD" is a hard unsupported, not a variant.
const SIMD_PROBE = new Uint8Array([0,97,115,109,1,0,0,0,1,5,1,96,0,1,123,3,2,1,0,10,10,1,8,0,65,0,253,15,253,98,11]);

export function detectVariant(env = globalThis) {
  const simd = typeof WebAssembly !== 'undefined' && WebAssembly.validate(SIMD_PROBE);
  const isolated = !!env.crossOriginIsolated && typeof SharedArrayBuffer !== 'undefined';
  const cores = (env.navigator && env.navigator.hardwareConcurrency) || 1;
  const threads = isolated ? Math.max(1, Math.min(4, cores)) : 1;
  return { simd, isolated, threads, supported: simd, reason: simd ? null : 'wasm-simd128 unavailable; no scalar build is shipped' };
}
