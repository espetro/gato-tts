import { broad, hasLetter, isVowel, sounds, symbols } from "./ipa.ts";

export type Sentence = { id: string; group: string; text: string };
export type Planted = { word: number; right: string; shown: string };
export type Item = { id: string; text: string; ipa: string; planted?: Planted };
export type Sheet = { language: string; pack: string; round: number; items: Item[]; symbols: string[] };
export type Random = () => number;

export const chance: Random = () => crypto.getRandomValues(new Uint32Array(1))[0]! / 2 ** 32;

const pick = <T>(from: readonly T[], random: Random): T => from[Math.floor(random() * from.length)]!;
export const shuffled = <T>(from: readonly T[], random: Random): T[] => {
  const out = [...from];
  for (let i = out.length - 1; i > 0; i--) {
    const j = Math.floor(random() * (i + 1));
    [out[i], out[j]] = [out[j]!, out[i]!];
  }
  return out;
};

export const crc32 = (s: string): number => {
  let c = ~0;
  for (const b of new TextEncoder().encode(s)) {
    c ^= b;
    for (let k = 0; k < 8; k++) c = (c >>> 1) ^ (c & 1 ? 0xedb88320 : 0);
  }
  return ~c >>> 0;
};

/** 40 of the sentences, always the same ones: 20 everyday, 10 numbers, 10 names, half of them sealed where there are enough. */
export function short(all: readonly Sentence[]): Sentence[] {
  const sorted = [...all].sort((a, b) => (a.id < b.id ? -1 : 1));
  return [...new Set(all.map((s) => s.group))].flatMap((group) => {
    const [open, sealed] = [0, 1].map((k) => sorted.filter((s) => s.group === group && crc32(s.id) % 2 === k)) as [Sentence[], Sentence[]];
    const want = group === "numbers" || group === "names" ? 5 : 10;
    const lack = (half: Sentence[]) => Math.max(0, want - half.length);
    return [...open.slice(0, want + lack(sealed)), ...sealed.slice(0, want + lack(open))];
  });
}

/** One clearly wrong sound in a reading, or nothing if no word is long enough. */
export function spoil(ipa: string, known: readonly string[], random: Random): Planted | undefined {
  const words = ipa.split(" ");
  const long = words.flatMap((w, i) => (sounds(w).length >= 4 ? [i] : []));
  if (!long.length) return;
  const word = pick(long, random), right = words[word]!, { sound, at } = pick(sounds(right), random);
  const others = known.filter((s) => isVowel(s) === isVowel(sound) && broad(s) !== broad(sound));
  if (!others.length) return;
  return { word, right, shown: right.slice(0, at) + pick(others, random) + right.slice(at + sound.length) };
}

export type SheetInput = {
  language: string;
  pack: string;
  sentences: readonly Sentence[];
  read: (text: string) => string;
  /** Readings that the speaker has corrected before. With them this is a second look at those sentences. */
  before?: Readonly<Record<string, string>>;
  round?: number;
  random?: Random;
};

/** The sentences for a speaker. One in five gets a mistake on purpose, which shows how closely the speaker looked. */
export function makeSheet({ language, pack, sentences, read, before, round = 1, random = chance }: SheetInput): Sheet {
  const readings = sentences.map((s) => read(s.text));
  const count = new Map<string, number>();
  for (const r of readings) for (const w of r.split(" ")) for (const { sound } of sounds(w)) count.set(sound, (count.get(sound) ?? 0) + 1);
  const known = [...count].filter(([, n]) => n >= 5).map(([s]) => s);
  const chosen = before ? sentences.filter((s) => before[s.id]) : short(sentences);
  const items: Item[] = shuffled(chosen, random).map(({ id, text }) => ({ id, text, ipa: before?.[id] ?? read(text) }));
  let left = Math.floor(items.length / 5);
  for (const item of items) {
    const planted = left > 0 ? spoil(item.ipa, known, random) : undefined;
    if (!planted) continue;
    item.planted = planted;
    item.ipa = item.ipa.split(" ").with(planted.word, planted.shown).join(" ");
    left--;
  }
  return { language, pack, round, items: shuffled(items, random), symbols: symbols([...readings, ...Object.values(before ?? {})]) };
}

export type Mark = { done?: boolean; skipped?: boolean; words: Record<number, string> };
export type Marks = Record<string, Mark>;

/** The words of a sentence as the speaker has them now; an empty one is removed. */
export const current = (item: Item, mark?: Mark): string[] => item.ipa.split(" ").map((w, i) => mark?.words[i] ?? w);
export const spoken = (item: Item, mark?: Mark): string => current(item, mark).filter(Boolean).join(" ");

export type Settled = { readings: Record<string, string>; found: number; planted: number; missed: Item[] };

/** The speaker's readings. Our own mistakes that they missed are put right. The same as `take` in g2p/bench/take.py. */
export function settle(sheet: Sheet, marks: Marks): Settled {
  const out: Settled = { readings: {}, found: 0, planted: 0, missed: [] };
  for (const item of sheet.items) {
    const mark = marks[item.id];
    if (!mark?.done) continue;
    const words = current(item, mark), p = item.planted;
    if (p) {
      out.planted++;
      if (words[p.word] === p.shown) {
        words[p.word] = p.right;
        out.missed.push(item);
      } else out.found++;
    }
    out.readings[item.id] = words.flatMap((w) => w.split(" ")).filter(hasLetter).join(" ");
  }
  return out;
}

export const ENOUGH = 0.75;

/** The answers as a file: a line about the sheet, then name, done, reading and our own mistake. g2p/bench/take.py reads it. */
export function toFile(sheet: Sheet, marks: Marks, note = ""): string {
  const head = [`# ${sheet.language}`, sheet.pack, note.replace(/\s+/g, " ").trim(), sheet.symbols.join("")];
  // A corrected word that became two keeps its place: "_" stands for the space.
  const rows = sheet.items.map((item) => {
    const mark = marks[item.id], p = item.planted;
    return [item.id, mark?.done ? "1" : "0", current(item, mark).map((w) => w.replaceAll(" ", "_") || "_").join(" "), p ? `${p.word} ${p.right} ${p.shown}` : ""];
  });
  return [head, ...rows].map((r) => r.join("\t") + "\n").join("");
}
