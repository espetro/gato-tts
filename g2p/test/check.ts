// Runs the shipped artifact, dist/g2p.wasm (engine/build.sh), on every pack. The files packs.<n>.test.ts share the
// languages between them, so that node runs them side by side.
import assert from "node:assert/strict";
import { existsSync, readFileSync, readdirSync } from "node:fs";
import { test } from "node:test";
import { build, files, load } from "../src/build.ts";
import { G2P } from "../src/g2p.ts";
import { finish, readWord, typed } from "../src/rules.ts";

const root = new URL("../", import.meta.url);
export const wasm = readFileSync(new URL("dist/g2p.wasm", root));
const text = (path: string): string => readFileSync(new URL(path, root), "utf8");

/** Inputs where the pack is known to differ from the Python converter, with the pack's own answer. README.md says why. */
const known = new Map(text("test/known.tsv").trimEnd().split("\n").map((l) => l.split("\t") as [string, string]));

/** Checks every fourth language, from the given one on. */
export function check(shard: number): void {
  for (const [k, language] of readdirSync(new URL("packs/", root)).entries()) if (k % 4 === shard) checkPack(language);
}

function checkPack(language: string): void {
  const { rules, meta } = load(language);
  const extra = files(language, meta);
  // Packs ported from a Python converter have its outputs, the others a list of words.
  const ported = existsSync(new URL(`packs/${language}/frozen.tsv`, root));
  const lines = text(`packs/${language}/${ported ? "frozen.tsv" : "words.txt"}`).trimEnd().split("\n");
  const frozen = lines.map((l) => l.split("\t") as [string, string]);
  const raw = new Set([...rules.sounds.keys(), ...rules.rules.flatMap((x) => x.pairs.flatMap(([from]) => [...from]))].filter((c) => (/^\p{L}$/u.test(c) || rules.text.signs.includes(c)) && c !== "ˑ"));
  const allowed = new Set([...String(meta.phones), ...rules.text.keep, "ˈ"]);

  if (ported) test(`${language}: the engine gives the frozen output`, async () => {
    const g = await G2P.load(wasm, build(language));
    assert.ok(frozen.length > 1000);
    assert.deepEqual(frozen.map(([s]) => [s, g.ipa(s)]), frozen.map(([s, x]) => [s, known.get(s) ?? x]));
  });

  // Splits and nets are only in the engine: the texts section and test/score.py look after those.
  if (!extra.net && !extra.lexicon) test(`${language}: the interpreter and the engine agree`, async () => {
    const g = await G2P.load(wasm, build(language));
    // Words of the exceptions table never reach the rules.
    const table = existsSync(new URL(`packs/${language}/exceptions.tsv`, root)) ? new Set(text(`packs/${language}/exceptions.tsv`).split("\n").map((l) => l.split("\t")[0])) : new Set();
    const words = [...rules.words.keys(), ...rules.unstressed, ...frozen.map(([s]) => typed(rules, s.toLowerCase()))]
      .filter((w) => w !== "" && !table.has(w) && [...w].every((c) => raw.has(c)));
    const differ = words.filter((w) => finish(rules, readWord(rules, w)) !== g.ipa(w));
    assert.ok(words.length > 800);
    assert.deepEqual(differ, []);
  });

  if (rules.texts.length > 0) test(`${language}: the texts of the rule file read as they say`, async () => {
    const g = await G2P.load(wasm, build(language));
    assert.deepEqual(rules.texts.map((x) => [x.word, g.ipa(x.word)]), rules.texts.map((x) => [x.word, x.ipa]));
  });

  test(`${language}: any text gives only declared symbols`, async () => {
    const g = await G2P.load(wasm, build(language));
    let seed = 1;
    const random = (n: number): number => (seed = (seed * 48271) % 2147483647) % n;
    const pool = [...raw, ..."aeiouàéíüçñlrsxygtnh'-·.  \n<>&*_[]@/:#0129ˑː°ßİǅŀ’“😀中мαע\u0301\u200d\u0000\ue200\ue210", "http://", "www.", "<b>", "|"];
    for (let k = 0; k < (extra.net ? 2000 : 20000); k++) {
      const s = Array.from({ length: random(24) }, () => pool[random(pool.length)]).join("");
      for (const c of g.ipa(s)) if (!allowed.has(c)) assert.fail(`${JSON.stringify(s)} gives ${JSON.stringify(c)}: ${g.ipa(s)}`);
    }
  });
}
