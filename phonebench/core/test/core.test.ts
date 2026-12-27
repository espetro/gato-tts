import { expect, test } from "vite-plus/test";
import { alone, broad, clean, crc32, makeSheet, Session, settle, short, sounds, spoil, symbols, toFile, type Sentence, type Sheet, type Store } from "../src/index.ts";

const seeded = (n: number) => () => ((n = (n * 48271) % 2147483647) / 2147483647);
const many: Sentence[] = Array.from({ length: 100 }, (_, i) => ({ id: crc32(`s${i}`).toString(16).padStart(8, "0"), group: i < 60 ? "everyday" : i < 80 ? "numbers" : "names", text: `kasa peroto ${i % 7} mulita` }));
const read = (t: string) => t.replace(/\d /, "sˈena ");
const store = (): Store & { all: Map<string, string> } => {
  const all = new Map<string, string>();
  return { all, getItem: (k) => all.get(k) ?? null, setItem: (k, v) => void all.set(k, v), removeItem: (k) => void all.delete(k) };
};

test("sounds keep their marks, stress is not a sound", () => {
  expect(sounds("ʃpˈiːlə")).toEqual([{ sound: "ʃ", at: 0 }, { sound: "p", at: 1 }, { sound: "iː", at: 3 }, { sound: "l", at: 5 }, { sound: "ə", at: 6 }]);
  expect(broad("ˈɛɾ")).toBe(broad("er"));
  expect(clean("  l'os   kasa ")).toBe("lˈos kasa");
  expect(symbols(["ˈola, ʧa!"])).toEqual(["a", "o", "l", "ʧ", "ˈ"]);
});

test("a symbol alone can be heard, a mark cannot", () => {
  expect([alone("e"), alone("s"), alone("d"), alone("ˈ"), alone("ː"), alone("\u0303")]).toEqual(["ˈe", "ˈasa", "dˈa", "", "", "ˈa\u0303"]);
});

test("a planted mistake is one clearly other sound in a longer word", () => {
  expect(spoil("aʊf deːm", ["a", "eː", "s"], seeded(1))).toBeUndefined();
  for (let n = 1; n < 200; n++) {
    const p = spoil("la pˈero, no", ["a", "ɛ", "e", "u", "r", "ɾ", "s"], seeded(n))!;
    expect(p.word).toBe(1);
    expect(p.right).toBe("pˈero,");
    expect(broad(p.shown)).not.toBe(broad(p.right));
    expect(p.shown.endsWith(",")).toBe(true);
  }
});

test("a sheet has 40 sentences, 8 of them with a mistake", () => {
  const few = short(many);
  expect(["everyday", "numbers", "names"].map((g) => few.filter((s) => s.group === g).length)).toEqual([20, 10, 10]);
  const sheet = makeSheet({ language: "xx", pack: "p", sentences: many, read, random: seeded(5) });
  expect(new Set(sheet.items.map((i) => i.id))).toEqual(new Set(few.map((s) => s.id)));
  const planted = sheet.items.filter((i) => i.planted);
  expect(planted.length).toBe(8);
  for (const i of planted) expect(i.ipa.split(" ")[i.planted!.word]).toBe(i.planted!.shown);
  for (const i of sheet.items) if (!i.planted) expect(i.ipa).toBe(read(i.text));
});

const sheet: Sheet = { language: "xx", pack: "p", round: 1, symbols: ["o", "s"], items: [
  { id: "a", text: "A", ipa: "go tu", planted: { word: 1, right: "to", shown: "tu" } },
  { id: "b", text: "B", ipa: "su me", planted: { word: 0, right: "so", shown: "su" } },
  { id: "c", text: "C", ipa: "no" },
  { id: "d", text: "D", ipa: "yes a ?" },
] };

test("missed mistakes are put right, what is not done does not count", () => {
  const got = settle(sheet, { a: { done: true, words: { 1: "to it" } }, b: { done: true, words: {} }, c: { skipped: true, words: {} }, d: { done: true, words: { 1: "" } } });
  expect(got).toMatchObject({ found: 1, planted: 2, readings: { a: "go to it", b: "so me", d: "yes" } });
  expect(got.missed.map((i) => i.id)).toEqual(["b"]);
});

test("the file keeps the place of split and removed words", () => {
  expect(toFile(sheet, { a: { done: true, words: { 1: "to it" } }, d: { done: true, words: { 1: "" } } }, "from\tthe north\n")).toBe(
    "# xx\tp\tfrom the north\tos\na\t1\tgo to_it\t1 to tu\nb\t0\tsu me\t0 so su\nc\t0\tno\t\nd\t1\tyes _ ?\t\n");
});

test("a second look starts from the speaker's readings", () => {
  const before = Object.fromEntries(short(many).slice(0, 10).map((s) => [s.id, "mirˈaka sola"]));
  const next = makeSheet({ language: "xx", pack: "p", sentences: many, read, before, round: 2, random: seeded(3) });
  expect(next.items.length).toBe(10);
  expect(next.items.filter((i) => i.planted).length).toBe(2);
  expect(next.items.filter((i) => !i.planted).every((i) => i.ipa === "mirˈaka sola")).toBe(true);
});

test("a session goes on where it was, and skips what is closed", () => {
  const kept = store(), s = new Session(sheet, kept);
  s.correct(s.item!, 1, "to");
  s.close("done");
  expect(s.at).toBe(1);
  s.go(2); s.close("skipped"); s.close("done");
  expect(s.at).toBe(1);
  const later = Session.open("xx", kept)!;
  expect([later.at, later.closed, later.finished, later.mark(sheet.items[0]!).words[1]]).toEqual([1, 3, false, "to"]);
  later.close("done");
  expect([later.finished, later.item]).toEqual([true, undefined]);
  later.correct(sheet.items[0]!, 1, "tu");
  expect(later.marks.a).toEqual({ words: {} });
  expect(Session.open("yy", kept)).toBeUndefined();
});

test("a full or closed store is said, not thrown", () => {
  const s = new Session(sheet, { ...store(), setItem: () => { throw new Error("full"); } });
  s.close("done");
  expect([s.saved, s.at]).toEqual([false, 1]);
});
