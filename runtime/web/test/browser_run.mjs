// Drive headless Chrome through the WebWorker runtime on the probe set.
// usage: node test/browser_run.mjs <probe.json> <outdir> [--isolated] [--model f.onnx] [--voice f.tvp] [--max N]
import fs from 'node:fs';
import path from 'node:path';
import puppeteer from 'puppeteer-core';
import { serve } from './serve.mjs';

const args = process.argv.slice(2);
const flag = (n, d) => (args.includes(n) ? args[args.indexOf(n) + 1] : d);
const probe = JSON.parse(fs.readFileSync(args[0], 'utf8')).slice(0, Number(flag('--max', 1e9)));
const outDir = args[1]; fs.mkdirSync(outDir, { recursive: true });
const isolated = args.includes('--isolated');
const model = flag('--model', 'kitten_tts_2_pico_en_int4.onnx'), voice = flag('--voice', 'voice_eleanor_en.fp32.tvp');
const GAP = 3600;

const { server, port, hits } = await serve({ isolated });
const browser = await puppeteer.launch({ executablePath: '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome', headless: true, args: ['--no-sandbox'] });
const result = { isolated, model, voice, utterances: [] };
try {
  const url = `http://127.0.0.1:${port}/test/browser/index.html?model=${model}&voice=${voice}`;
  const load = async () => { const page = await browser.newPage(); page.on('pageerror', (e) => console.error('pageerror', e.message)); await page.goto(url); await page.waitForFunction('window.ready'); return page; };
  let page = await load();
  result.crossOriginIsolated = await page.evaluate(() => window.tts.isolated);
  result.cold = await page.evaluate(() => window.tts.init());
  result.cacheKeys = await page.evaluate(() => window.tts.cacheKeys());
  await page.close();
  // Second page load: must come from the Cache API without hitting the network for model/voice.
  const hitsBefore = hits.filter((h) => h.startsWith('/artifacts/')).length;
  page = await load();
  result.warm = await page.evaluate(() => window.tts.init());
  result.networkArtifactHitsOnWarm = hits.filter((h) => h.startsWith('/artifacts/')).length - hitsBefore;
  await page.evaluate(() => window.tts.synth(0, [[0, 50, 10, 0]])); // warmup
  let i = 1, audioSec = 0, wall = 0;
  for (const u of probe) {
    const r = await page.evaluate((id, chunks) => window.tts.synth(id, chunks), i++, u.chunks);
    const n = r.parts.reduce((a, p) => a + p.length, 0) + GAP * (r.parts.length - 1);
    const pcm = new Float32Array(n); let o = 0;
    r.parts.forEach((p, k) => { pcm.set(p, o); o += p.length + (k < r.parts.length - 1 ? GAP : 0); });
    fs.writeFileSync(path.join(outDir, u.id + '.f32'), Buffer.from(pcm.buffer));
    audioSec += n / 24000; wall += r.totalMs / 1000;
    result.utterances.push({ id: u.id, samples: n, chunks: r.parts.length, firstMs: r.firstMs, totalMs: r.totalMs });
  }
  result.rtf = wall / audioSec; result.audioSec = audioSec; result.wallSec = wall;
} finally { await browser.close(); server.close(); }
fs.writeFileSync(path.join(outDir, 'result.json'), JSON.stringify(result, null, 1));
console.log(JSON.stringify({ isolated: result.crossOriginIsolated, variant: result.warm.variant, rtf: result.rtf, coldFromCache: result.cold.fromCache, warmFromCache: result.warm.fromCache, warmNetworkHits: result.networkArtifactHitsOnWarm, cacheKeys: result.cacheKeys }, null, 1));
