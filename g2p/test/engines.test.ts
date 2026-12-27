// The engine we ship (engine/, Blood) against the one it was ported from (engine-rust/). Two programs that agree on
// every pack are unlikely to share a compiler's mistake. engine-rust/build.sh writes the second file.
import assert from "node:assert/strict";
import { existsSync, readFileSync, readdirSync } from "node:fs";
import { test } from "node:test";
import { build, load } from "../src/build.ts";
import { G2P } from "../src/g2p.ts";

const root = new URL("../", import.meta.url);
const other = new URL("dist/g2p-rust.wasm", root);
const signs = [":çŋ", "1999 3.5% 12:30", "1.234.567 1,234.5", "3º 2nd 10€ $5.20", "«a-b» ’n’ \u{1f600}", "\ud800", ""];
const noise = [..." '’`\".,-:%/€0123456789\u0301\u0327\u00ad\u200dλжあ"];

for (const language of readdirSync(new URL("packs/", root))) {
  test(`${language}: both engines read alike`, { skip: !existsSync(other) }, async () => {
    const pack = build(language);
    const [a, b] = await Promise.all(["dist/g2p.wasm", "dist/g2p-rust.wasm"].map((f) => G2P.load(readFileSync(new URL(f, root)), pack)));
    const words = ["words.txt", "sample.tsv", "frozen.tsv"].map((f) => new URL(`packs/${language}/${f}`, root)).filter((f) => existsSync(f))
      .flatMap((f) => readFileSync(f, "utf8").trimEnd().split("\n").map((l) => l.split("\t")[0]!));
    const some = words.filter((_, i) => i % Math.ceil(words.length / 500) === 0);
    const texts = [...some, ...load(language).rules.text.replace.map(([from]) => from.trim()), ...some.slice(0, 50).map((w) => `${w}'`), ...some.slice(0, 50).map((w) => w.normalize("NFD")), some.slice(0, 200).join(" "), ...signs,
      ...Array.from({ length: 100 }, (_, i) => `${i * i * 37} ${i}`)];
    // Noise from the letters of the words, with signs between them. Always the same, so that a failure can be repeated.
    const letters = [...new Set(words.join(""))];
    let seed = 7;
    const pick = (list: string[]): string => list[(seed = (seed * 48271) % 2147483647) % list.length]!;
    for (let i = 0; i < 400; i++) texts.push(Array.from({ length: 1 + (i % 12) }, (_, k) => pick((i + k) % 3 ? letters : noise)).join(""));
    // Roman numerals and prices, by the words and signs that the pack has for them.
    const { roman, money } = { roman: load(language).rules.numbers.filter((x) => x.key.startsWith("roman")).flatMap((x) => x.key.split(/\s+/).slice(1)), money: ["€", "$", "R$", "£", "kg", "m", ""] };
    const numerals = ["I", "IV", "VIII", "IX", "XX", "XXXIX", "XXe", "Ier", "XXXX", "i", "V2"];
    for (let i = 0; i < 300; i++) {
      const near = roman.length ? pick(roman) : "x", say = pick([near, near.toUpperCase()]);
      texts.push(`${say} ${pick(numerals)}${pick([" i ", " y ", "-", ", ", " con ", ". "])}${pick(numerals)} ${say}`);
      const n = `${i % 23}${pick([",", "."])}${pick(["00", "05", "50", "75", "5", "141"])}`;
      texts.push(`${pick(money)}${pick([" ", ""])}${n}${pick([" ", ""])}${pick(money)}${pick(["", ".", " a", "a"])}`);
    }
    assert.ok(texts.length > 550);
    assert.deepEqual(texts.map((t) => a!.ipa(t)), texts.map((t) => b!.ipa(t)));
  });
}
