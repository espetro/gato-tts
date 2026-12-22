// Static server for browser tests. isolated=true adds COOP/COEP so crossOriginIsolated is true.
import http from 'node:http';
import fs from 'node:fs';
import path from 'node:path';
import zlib from 'node:zlib';

const WEB = new URL('..', import.meta.url).pathname;
const ART = path.resolve(WEB, '../artifacts');
const TYPES = { '.mjs': 'text/javascript', '.js': 'text/javascript', '.html': 'text/html', '.wasm': 'application/wasm', '.json': 'application/json' };

export function serve({ isolated = false, port = 0, extra = {} } = {}) {
  const hits = [];
  const server = http.createServer((req, res) => {
    const url = new URL(req.url, 'http://x');
    let file;
    if (url.pathname.startsWith('/artifacts/')) file = path.join(ART, url.pathname.slice(11));
    else if (url.pathname.startsWith('/extra/') && extra[url.pathname.slice(7)]) file = extra[url.pathname.slice(7)];
    else file = path.join(WEB, url.pathname);
    if (!file.startsWith(WEB) && !file.startsWith(ART) && !Object.values(extra).includes(file)) { res.writeHead(403).end(); return; }
    if (!fs.existsSync(file) || fs.statSync(file).isDirectory()) { res.writeHead(404).end(); return; }
    hits.push(url.pathname);
    const h = { 'content-type': TYPES[path.extname(file)] || 'application/octet-stream', 'cache-control': 'no-store' };
    if (isolated) { h['cross-origin-opener-policy'] = 'same-origin'; h['cross-origin-embedder-policy'] = 'require-corp'; h['cross-origin-resource-policy'] = 'same-origin'; }
    const buf = fs.readFileSync(file);
    // Stream in 64KB pieces so the chunked fetch path is actually exercised.
    h['content-length'] = buf.length; res.writeHead(200, h);
    let o = 0; const pump = () => { while (o < buf.length) { const ok = res.write(buf.subarray(o, o + 65536)); o += 65536; if (!ok) return res.once('drain', pump); } res.end(); }; pump();
  });
  return new Promise((r) => server.listen(port, '127.0.0.1', () => r({ server, port: server.address().port, hits })));
}
