// Exact phoneme-string parity of the JS G2P against the Python reference dump.
// usage: node g2p_parity.mjs <g2p_en.json> <ref.json> [--verbose]
import { readFileSync } from 'node:fs';
import { EnglishFrontend } from '../web/src/g2p/frontend.mjs';
import { loadPacked } from '../web/src/g2p/lexdata.mjs';
const [dataPath, refPath] = process.argv.slice(2, 4), verbose = process.argv.includes('--verbose');
const fe = new EnglishFrontend(loadPacked(readFileSync(dataPath)));
let ref = JSON.parse(readFileSync(refPath));
// --no-bart: keep only utterances where the reference never used the BART fallback (the JS port ships without it)
if (process.argv.includes('--no-bart')) ref = ref.filter((u) => !(u.fallback || []).some((f) => String(f[2]).includes('BART')));
const lev = (a, b) => { a = [...a]; b = [...b]; const d = Array.from({ length: a.length + 1 }, (_, i) => [i, ...Array(b.length).fill(0)]);
  for (let j = 1; j <= b.length; j++) d[0][j] = j;
  for (let i = 1; i <= a.length; i++) for (let j = 1; j <= b.length; j++) d[i][j] = Math.min(d[i-1][j] + 1, d[i][j-1] + 1, d[i-1][j-1] + (a[i-1] === b[j-1] ? 0 : 1));
  return d[a.length][b.length]; };
let exact = 0, chars = 0, errs = 0; const bad = [];
const t0 = performance.now();
for (const u of ref) {
  const got = fe.phonemize(u.text), want = u.chunks;
  const g = got.join(' | '), w = want.join(' | ');
  const e = lev(g, w); chars += [...w].length; errs += e;
  if (g === w) exact++; else bad.push({ id: u.id, e, got: g, want: w });
}
const ms = performance.now() - t0;
console.log(JSON.stringify({ n: ref.length, exact, exact_rate: +(exact / ref.length).toFixed(4), phoneme_error_rate: +(errs / chars).toFixed(5), total_ms: +ms.toFixed(1) }));
if (verbose) for (const b of bad) { console.log(`\n${b.id} edits=${b.e}\n  got : ${b.got}\n  want: ${b.want}`); }
