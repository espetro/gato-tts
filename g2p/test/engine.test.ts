// The engine, dist/g2p.wasm, and the build on small rule files. test/check.ts holds the checks of every pack.
import assert from "node:assert/strict";
import { test } from "node:test";
import { build, checkExamples, checkPhones, checkSources } from "../src/build.ts";
import { pack } from "../src/compile.ts";
import { G2P } from "../src/g2p.ts";
import { finish, parseRules, readWord } from "../src/rules.ts";
import { wasm } from "./check.ts";

const source = { name: "x", used_for: "y" };

test("a letter that only rules know still tells words apart", async () => {
  const r = parseRules("[sets]\nV = a i\n[rules]\nc -> {S}\ns -> z / <V>_<V>\nx -> k{S}\n[sounds]\na = a / a\ni = i / i\nb = b\nk = k\ns = s\nz = z\n{S} = s\n[stress]\nsecond\n");
  const g = await G2P.load(wasm, pack(r));
  assert.deepEqual(["basi", "baci", "bax", "bas"].map((w) => g.ipa(w)), ["bˈazi", "bˈasi", "bˈaks", "bˈas"]);
});

test("rules with starred, negated and double-edged contexts mean the same to the interpreter and the engine", async () => {
  const r = parseRules("[sets]\nV = a o\n[rules]\na -> o / _<^V><^V>*a\nb -> d / #_#\nd -> 0 / <V>_<V>*#\n[sounds]\na = a / a\no = o / o\nb = b\nd = d\nk = k\n[stress]\nlast\n");
  const g = await G2P.load(wasm, pack(r));
  const letters = "abdko";
  const words = Array.from({ length: 5 ** 5 }, (_, i) => [...i.toString(5)].map((d) => letters[Number(d)]).join(""));
  assert.deepEqual(words.map((w) => g.ipa(w)), words.map((w) => finish(r, readWord(r, w))));
  assert.deepEqual(["akka", "b", "bab", "adaa"].map((w) => g.ipa(w)), ["okkˈa", "d", "bˈab", "oaˈa"]);
});

test("a letter without a name of its own is an error, not an endless loop", () => {
  const r = parseRules("[rules]\nq -> q\n[sounds]\na = a / a\nb = b\n[letters]\nvowels = a\nb = ba\n[stress]\nsecond\n");
  assert.throws(() => readWord(r, "ç"), /no sound for letter ç/);
});

test("a quotation mark after a comma does not swallow the space", async () => {
  const g = await G2P.load(wasm, build("en"));
  assert.equal(g.ipa("‘Yes,’ he said."), "jˈɛs, hi sˈɛd.");
  assert.equal(g.ipa("the dogs’ tails"), "ðə dˈɑɡz tˈeɪlz");
});

test("numbers are read by the rules of CLDR", async () => {
  const cldr = "%a:\n0: nul;\n1: a;\n2: b;\n3: o;\n10: ka[ >>];\n20: <<ka[ >>];\n100: << dak[ >>];\n1000: << bad[ >>];\n%y:\n0: =%a=;\n1100/100: << dak[ >>];\n%o:\n0: =%a=bo;\n";
  const r = parseRules("[sounds]\na = a / a\no = o / o\nb = b\nd = d\nk = k\n[stress]\nnone\n[numbers]\ncardinal = %a\nyear = %y 1100 1999\nordinal o = %o\ngroup = .\npoint , = kob\nminus = mon\nunit % = do\nunit $ = od\nunit d$ = ob\nunit dd = da|dab\n");
  const g = await G2P.load(wasm, pack(r, { numbers: cldr }));
  const said = { "3": "o", "12": "ka b", "20": "bka", "203": "b dak o", "2.003": "b bad o", "1200": "ka b dak", "1.200": "a bad b dak", "2o": "bbo", "3,12": "o kob a b", "-2": "o b", "20%": "bka do", "$3": "o od", "1.2.3": "a b o", "a3b": "a o b", "03": "o", "d$3": "o ob", "3 d$": "o ob", "3dd": "o dab", "1 dd": "a da", "3 ddo": "o ddo", "dd 3": "dd o", "3dd한": "o dab" };
  for (const [s, words] of Object.entries(said)) assert.equal(g.ipa(s), words, s);
});

test("a rule from nothing puts a letter in, the same way in the interpreter and the engine", async () => {
  const r = parseRules("[sets]\nV = a o\n[rules]\n0 -> d / <V>_<V>\n0 -> b / o_#\n0 -> k / #_a\n[sounds]\na = a / a\no = o / o\nb = b\nd = d\nk = k\n[stress]\nnone\n");
  const g = await G2P.load(wasm, pack(r));
  const words = Array.from({ length: 5 ** 4 }, (_, i) => [...i.toString(5)].map((d) => "abdko"[Number(d)]).join(""));
  assert.deepEqual(words.map((w) => g.ipa(w)), words.map((w) => finish(r, readWord(r, w))));
  assert.deepEqual(["ao", "oo", "bab", "aoa"].map((w) => g.ipa(w)), ["kadob", "odob", "bab", "kadoda"]);
});

test("with accents and none, only a written accent is stressed", async () => {
  const r = parseRules("[sounds]\na = a / a\ná = a / a\nb = b\n[stress]\naccent á\nnone\n");
  const g = await G2P.load(wasm, pack(r));
  const words = Array.from({ length: 3 ** 5 }, (_, i) => [...i.toString(3)].map((d) => "aáb"[Number(d)]).join(""));
  assert.deepEqual(words.map((w) => g.ipa(w)), words.map((w) => finish(r, readWord(r, w))));
  assert.deepEqual(["ba", "bá", "baba", "bába"].map((w) => g.ipa(w)), ["ba", "bˈa", "baba", "bˈaba"]);
});

test("a quotation mark among the signs belongs to a word only between letters", async () => {
  const r = parseRules("[text]\nsigns = \"\n[rules]\n\" -> d\n[sounds]\na = a / a\nb = b\nd = d\n[stress]\nnone\n");
  const g = await G2P.load(wasm, pack(r));
  assert.equal(g.ipa('ab"a'), "abda");
  assert.equal(g.ipa('"ab" a').replace(/\s+/g, " ").trim(), "ab a");
});

test("groups of two digits are read the Indian way", async () => {
  const cldr = "%a:\n0: nul;\n1: a;\n2: b;\n3: o;\n10: ka[ >>];\n20: <<ka[ >>];\n100: << dak[ >>];\n1000: << bad[ >>];\n100000: << kob[ >>];\n";
  const r = parseRules("[sounds]\na = a / a\no = o / o\nb = b\nd = d\nk = k\nn = n\nu = u / u\nl = l\n[stress]\nnone\n[numbers]\ncardinal = %a\ngroup = ,\n");
  const g = await G2P.load(wasm, pack(r, { numbers: cldr }));
  for (const [s, words] of Object.entries({ "1,02,003": "a kob b bad o", "12,01,000": "ka b kob a bad", "2,003": "b bad o", "1,2": "a b", "1,20,3": "a bka o" })) {
    assert.equal(g.ipa(s).replace(/\s+/g, " ").trim(), words, s);
  }
});

test("a run of letters is split into the cheapest words", async () => {
  const r = parseRules("[sounds]\na = a / a\nb = b\nd = d\n[stress]\nnone\n[split]\nother = 9\n");
  const g = await G2P.load(wasm, pack(r, { lexicon: "ab\t2\nba\t2\naba\t5\nd\t1\tda\n" }));
  assert.equal(g.ipa("abbad aba b"), "ab ba da aba b");
});

test("the Catalan reference writes v in -vos; the pack has no such sound", async () => {
  const g = await G2P.load(wasm, build("ca"));
  assert.equal(g.ipa("fer-vos"), "fˈeɾbus");
});

test("a source needs a licence from the allowed list", () => {
  checkSources({ sources: [{ ...source, license: "CC0-1.0" }] });
  assert.throws(() => checkSources({}), /no \[\[sources\]\]/);
  assert.throws(() => checkSources({ sources: [source] }), /no license/);
  for (const license of ["GPL-3.0-or-later", "CC-BY-SA-4.0", "CC-BY-NC-4.0", "unknown"]) {
    assert.throws(() => checkSources({ sources: [{ ...source, license }] }), /not on the allowed list/);
  }
});

test("a wrong example and an undeclared phone are refused", () => {
  const base = "[sounds]\na = a / a\nb = b\n[stress]\nlast\n";
  assert.throws(() => checkExamples(parseRules(base + "[tests]\nba bˈo\n")), /should be bˈo, is bˈa/);
  assert.throws(() => checkPhones(parseRules(base), { phones: "a ˈ" }), /missing from pack.toml: b/);
});

test("a broken pack is refused with a reason", async () => {
  await assert.rejects(G2P.load(wasm, new Uint8Array([9, 0, 0, 0])), /pack refused: pack too short/);
  const headed = (head: string): Uint8Array => {
    const text = new TextEncoder().encode(head);
    return new Uint8Array([...new Uint8Array(new Uint32Array([text.length]).buffer), ...text]);
  };
  await assert.rejects(G2P.load(wasm, headed('{"text": ')), /pack refused: .*at byte 9/);
  await assert.rejects(G2P.load(wasm, headed("[".repeat(100_000))), /pack refused: ./);
  await assert.rejects(G2P.load(wasm, headed('{"text": {"letters": ["ab"]}}')), /letters.*one letter/);
});
