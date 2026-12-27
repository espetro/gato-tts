// The engine has its own GRU. It has to give the labels that PyTorch gave with the same stored weights: training/tag.py
// writes them to sample.tsv for rows that the net was not trained on.
import assert from "node:assert/strict";
import { existsSync, readFileSync, readdirSync } from "node:fs";
import { test } from "node:test";
import { files, load } from "../src/build.ts";
import { pack } from "../src/compile.ts";
import { G2P } from "../src/g2p.ts";
import { parseRules } from "../src/rules.ts";

const root = new URL("../", import.meta.url);
const wasm = readFileSync(new URL("dist/g2p.wasm", root));

for (const language of readdirSync(new URL("packs/", root))) {
  if (!existsSync(new URL(`packs/${language}/net.json`, root))) continue;
  test(`${language}: the engine's net gives the labels of the trained one`, async () => {
    const { net } = files(language, load(language).meta);
    // A pack that says the number of each label: one letter and one phone for every label.
    const letter = (i: number): string => String.fromCodePoint(0xf000 + i);
    const phone = (i: number): string => String.fromCodePoint(0x4e00 + i);
    const labels = net!.shape.labels;
    // The signs that this net reads inside words, such as the quote marks in Hebrew initials.
    const signs = [...new Set(["'", ...net!.shape.letters.filter((c) => !/[\p{L}\p{M}\s]/u.test(c))])].join("");
    const rules = parseRules(`[sounds]\n${labels.map((_, i) => `${letter(i)} = ${phone(i)}\n`).join("")}[stress]\nnone\n[text]\nsigns = ${signs}\n`);
    const g = await G2P.load(wasm, pack(rules, { net: { shape: { ...net!.shape, labels: labels.map((_, i) => letter(i)), keep: false }, weights: net!.weights } }));
    const rows = readFileSync(new URL(`packs/${language}/sample.tsv`, root), "utf8").trimEnd().split("\n").map((l) => l.split("\t") as [string, string])
      .filter(([letters]) => !/^'|'$/.test(letters)); // the engine takes those for quotation marks
    const said = rows.map(([letters]) => [...g.ipa(letters)].map((c) => (c === " " ? " " : labels[c.codePointAt(0)! - 0x4e00])));
    const want = rows.map(([letters, line]) => line.split(" ").map((l, i) => ([...letters][i] === " " ? " " : l === "-" ? "" : l)));
    const differ = rows.filter((_, i) => JSON.stringify(said[i]) !== JSON.stringify(want[i])).map(([w]) => w);
    assert.ok(rows.length >= 300);
    assert.deepEqual(differ, []);
  });
}
