// No pack may drop a number or read two numbers the same way: a voice would skip what it was asked to say.
import assert from "node:assert/strict";
import { readFileSync, readdirSync } from "node:fs";
import { test } from "node:test";
import { build } from "../src/build.ts";
import { G2P } from "../src/g2p.ts";

const root = new URL("../", import.meta.url);
const wasm = readFileSync(new URL("dist/g2p.wasm", root));
const numbers = [..."0123456789", "10", "11", "21", "100", "101", "1000", "2027", "1000000"];
const pairs: [string, string][] = [["12", "21"], ["1,5", "15"], ["3.14", "314"], ["007", "7"], ["-5", "5"], ["5%", "5"], ["5 €", "5"], ["5 $", "5"], ["21:30", "21"], ["03/05/2027", "2027"], ["3/4", "34"]];

for (const language of readdirSync(new URL("packs/", root))) {
  test(`${language}: no number is dropped`, async () => {
    const g = await G2P.load(wasm, build(language));
    const read = numbers.map((n) => g.ipa(n).trim());
    assert.deepEqual(numbers.filter((_, i) => read[i] === ""), [], "numbers read as nothing");
    assert.deepEqual(numbers.filter((_, i) => read.indexOf(read[i]!) !== i), [], "numbers read like an earlier one");
    assert.deepEqual(pairs.filter(([a, b]) => g.ipa(a) === g.ipa(b)), [], "texts read alike");
  });
}
