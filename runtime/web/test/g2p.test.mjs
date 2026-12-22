import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync, existsSync } from 'node:fs';
import { EnglishFrontend } from '../src/g2p/frontend.mjs';
import { loadPacked } from '../src/g2p/lexdata.mjs';
const bin = new URL('../../artifacts/g2p_en.bin', import.meta.url);
const skip = existsSync(bin) ? false : 'g2p_en.bin missing (run runtime/tools/pack_g2p.py)';
const fx = (n) => JSON.parse(readFileSync(new URL(`./fixtures/${n}`, import.meta.url)));
const rate = (fe, ref) => ref.filter((u) => fe.phonemize(u.text).join(' | ') === u.chunks.join(' | ')).length;
test('g2p: exact phoneme parity floors vs python reference', { skip }, () => {
  const fe = new EnglishFrontend(loadPacked(readFileSync(bin)));
  const hard = fx('g2p_ref_hardtext.json'), held = fx('g2p_ref_heldout.json');
  assert.ok(rate(fe, hard) >= 18, `hardtext ${rate(fe, hard)}/${hard.length}`);
  assert.ok(rate(fe, held) >= 47, `heldout ${rate(fe, held)}/${held.length}`);
});
test('g2p: exact output for pinned sentences', { skip }, () => {
  const fe = new EnglishFrontend(loadPacked(readFileSync(bin)));
  assert.deepEqual(fe.phonemize('Hello world.'), ['həlˈO wˈɜɹld.']);
  assert.deepEqual(fe.phonemize('I read 12 books in 2020.'), ['ˌI ɹˈɛd twˈɛlv bˈʊks ɪn twˈɛnti twˈɛnti.']);
  assert.deepEqual(fe.phonemize('Dr. Smith paid $5.50.'), ['dˈɑktəɹ smˈɪθ pˈAd fˈIv dˈɑləɹz ænd fˈɪfti sˈɛnts.']);
  const c = fe.chunks('Hello world.');
  assert.ok(c.every((t) => t[0] === 0 && t[t.length - 1] === 0));
});
