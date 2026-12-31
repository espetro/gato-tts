// Drive the REAL durable instrument at listener-6d/<lang>/ in a browser.
//
// The browser test in listener_page.test.mjs builds a synthetic page with a
// stub pair table. That proves the page's script behaves, but it does not
// prove that the artifact a human listener will actually open works: the
// durable page, its real clip files, its real hashes, and the real checker
// that scores the download.
//
// This runs a full 20-pair session on the shipped instrument and then hands
// the download to the real analysis. If the instrument a listener is given
// cannot be completed or cannot be scored, that has to be found here, not
// after a person has spent five minutes on it.
//
// usage: node --test ../../listener-6d-real.test.mjs
import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import os from 'node:os';
import http from 'node:http';
import { execFileSync } from 'node:child_process';
import puppeteer from 'puppeteer-core';
import { readDownloadedAnswers } from './download_helpers.mjs';

const CHROME = '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome';
const REPO = path.resolve(path.dirname(new URL(import.meta.url).pathname), '..', '..', '..');
const PY = path.join(REPO, '.venv', 'bin', 'python');
const LANGS = ['ca', 'gl', 'pl'];

function serveDir(dir) {
  const types = { '.html': 'text/html', '.wav': 'audio/wav', '.json': 'application/json' };
  const server = http.createServer((req, res) => {
    const rel = decodeURIComponent(req.url.split('?')[0]).replace(/^\/+/, '');
    const file = path.join(dir, rel);
    if (!file.startsWith(dir) || !fs.existsSync(file) || fs.statSync(file).isDirectory()) {
      res.writeHead(404); res.end('not found'); return;
    }
    res.writeHead(200, { 'content-type': types[path.extname(file)] || 'application/octet-stream' });
    fs.createReadStream(file).pipe(res);
  });
  return new Promise((resolve) => server.listen(0, '127.0.0.1', () => resolve(server)));
}

async function downloadAnswers(page, dir, lang, listener) {
  const client = await page.createCDPSession();
  await client.send('Browser.setDownloadBehavior', { behavior: 'allow', downloadPath: dir });
  await page.click('#download');
  const file = path.join(dir, `listener-${lang}-${listener}.json`);
  return readDownloadedAnswers(file);
}

for (const lang of LANGS) {
  test(`the shipped ${lang} instrument completes a full session and scores`, async (t) => {
    const dir = path.join(REPO, 'listener-6d', lang);
    const key = JSON.parse(fs.readFileSync(path.join(dir, 'pairs.json'), 'utf8'));
    assert.equal(key.lang, lang);
    assert.equal(key.pairs.length, 20, 'the instrument has 20 pairs');

    const server = await serveDir(dir);
    const port = server.address().port;
    const browser = await puppeteer.launch({
      executablePath: CHROME, headless: true, args: ['--no-sandbox'],
    });
    const tmp = fs.mkdtempSync(path.join(os.tmpdir(), `listener6d-${lang}-`));
    t.after(async () => {
      await browser.close();
      server.close();
      fs.rmSync(tmp, { recursive: true, force: true });
    });

    const page = await browser.newPage();
    const errors = [];
    page.on('pageerror', (e) => errors.push(e.message));
    const missing = [];
    page.on('requestfailed', (r) => missing.push(r.url()));
    await page.goto(`http://127.0.0.1:${port}/page.html?listener=REAL-${lang}`, { waitUntil: 'load' });

    assert.equal(errors.length, 0, `the page must not raise: ${errors.join('; ')}`);
    assert.equal(await page.$eval('#counter', (e) => e.textContent), '0 of 20');

    // Every clip the page points at has to be fetchable, or the listener
    // presses play and hears nothing.
    const srcs = await page.evaluate(() => PAIRS.flatMap((p) => [p.a.src, p.b.src]));
    assert.equal(srcs.length, 40);
    for (const src of srcs) {
      const res = await fetch(`http://127.0.0.1:${port}/${src}`);
      assert.equal(res.status, 200, `clip ${src} must be served`);
      assert.ok(res.headers.get('content-type').includes('audio'), `${src} must be audio`);
    }

    // Answer every pair. The first clip is chosen every time, which is the
    // case that used to be scored backwards.
    for (let i = 1; i <= 20; i++) {
      await page.click(`.pair:nth-of-type(${i}) [data-side="A"]`);
    }
    assert.equal(await page.$eval('#counter', (e) => e.textContent), '20 of 20');
    assert.equal(errors.length, 0, `the page must not raise: ${errors.join('; ')}`);

    const parsed = await downloadAnswers(page, tmp, lang, `REAL-${lang}`);
    assert.equal(parsed.listener_id, `REAL-${lang}`);
    assert.equal(parsed.lang, lang);
    assert.equal(parsed.responses.length, 20);
    assert.deepEqual([...new Set(parsed.responses.map((r) => r.choice))], ['A']);

    // The page's own hashes have to satisfy the real checker.
    const out = path.join(tmp, 'scored.json');
    execFileSync(PY, [
      '-m', 'ttseval.listener_analysis',
      '--instrument', dir,
      '--responses', path.join(tmp, `listener-${lang}-REAL-${lang}.json`),
      '--out', out,
    ], { cwd: REPO, env: { ...process.env, PYTHONPATH: `${REPO}:${path.join(REPO, 'eval')}` } });

    const scored = JSON.parse(fs.readFileSync(out, 'utf8'));
    const verdict = scored.verdicts[lang];
    assert.equal(verdict.n_rejected, 0, 'no answer may be rejected');
    assert.equal(verdict.n_unchecked, 0, 'every answer carries its hashes');
    assert.equal(verdict.n_duplicate, 0);
    assert.equal(verdict.n_responses, 20);
    assert.equal(verdict.n_listeners, 1);
    assert.equal(scored.clip_problems[lang].length, 0, 'no clip problem');

    // A first-clip-always listener splits their votes the way the layout
    // splits the first clips between the arms. The count is derived from the
    // key rather than asserted, since a constant here would be a property of
    // the seed. File A holds the candidate exactly when the baseline sits on
    // B, so the candidate wins are the baseline-on-B pairs.
    const expectedCandidate = key.pairs.filter((p) => p.baseline_side === 'B').length;
    assert.equal(verdict.n_candidate_wins, expectedCandidate,
      'candidate wins equal the number of pairs whose first clip is the candidate');
    assert.equal(verdict.n_baseline_wins, 20 - expectedCandidate);
    assert.equal(verdict.n_candidate_wins + verdict.n_baseline_wins, 20);

    // Every hash the page emitted is the hash of the file it actually played.
    for (const response of parsed.responses) {
      const pair = key.pairs.find((p) => p.pair_id === response.pair_id);
      const aHash = pair.baseline_side === 'A' ? pair.baseline_hash : pair.candidate_hash;
      const bHash = pair.baseline_side === 'A' ? pair.candidate_hash : pair.baseline_hash;
      assert.equal(response.a_hash, aHash, `${response.pair_id} A hash`);
      assert.equal(response.b_hash, bHash, `${response.pair_id} B hash`);
    }

    assert.equal(missing.length, 0, `no request may fail: ${missing.join('; ')}`);
  });
}
