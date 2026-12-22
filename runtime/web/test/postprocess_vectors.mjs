// Reads {wav:[...], dur:[...], keep:bool} cases on stdin (JSON), prints postprocess() results as JSON.
import fs from 'node:fs';
import { postprocess } from '../src/core.mjs';
const cases = JSON.parse(fs.readFileSync(0, 'utf8'));
console.log(JSON.stringify(cases.map((c) => Array.from(postprocess(Float32Array.from(c.wav), c.dur.map(BigInt), c.keep)))));
