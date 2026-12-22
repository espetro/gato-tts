// Chunked streaming fetch with Cache API persistence.
// Returns Uint8Array; reports progress per network chunk. `cacheStore` is injectable for tests.
export async function fetchCached(url, { cacheName = 'tiny-tts-v1', cacheStore = globalThis.caches, onProgress } = {}) {
  const cache = cacheStore ? await cacheStore.open(cacheName) : null;
  const hit = cache && await cache.match(url);
  if (hit) {
    const bytes = new Uint8Array(await hit.arrayBuffer());
    onProgress?.({ url, loaded: bytes.length, total: bytes.length, fromCache: true });
    return bytes;
  }
  const res = await fetch(url);
  if (!res.ok) throw new Error(`fetch ${url}: ${res.status}`);
  const total = Number(res.headers.get('content-length')) || 0;
  const reader = res.body.getReader();
  const parts = []; let loaded = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    parts.push(value); loaded += value.length;
    onProgress?.({ url, loaded, total, fromCache: false });
  }
  const bytes = new Uint8Array(loaded); let o = 0;
  for (const p of parts) { bytes.set(p, o); o += p.length; }
  if (cache) await cache.put(url, new Response(bytes, { headers: { 'content-type': 'application/octet-stream' } }));
  return bytes;
}
