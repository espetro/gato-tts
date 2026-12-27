// A pack file: the length of its head (u32, little endian), the head as JSON, then tables and weights.
// engine/src/lib.rs reads it.
import { parseNumbers } from "./numbers.ts";
import { CLITIC, PackError, mark, readWord, type Anchored, type Rule, type Rules } from "./rules.ts";

/** The files of a pack beside its rules, as they are. */
export type Files = {
  /** Number rules in the notation of CLDR. */
  numbers?: string;
  /** Lines "word TAB phones", or "word TAB @spelling". */
  exceptions?: string;
  /** Lines "word TAB price", or "word TAB price TAB spelling". */
  lexicon?: string;
  /** What training/tag.py writes. */
  net?: { shape: Record<string, unknown> & { labels: string[] }; weights: Uint8Array };
};

const utf8 = new TextEncoder();

/** Lines sorted by the bytes of their keys. For UTF-8 that is the order of code points. */
export function table(rows: Iterable<[string, string]>): Uint8Array {
  const lines = [...new Map(rows)].map(([k, v]): [Uint8Array, string] => {
    if (/[\t\n]/.test(k) || /\n/.test(v)) throw new PackError(`a table cannot hold ${JSON.stringify(k)}`);
    return [utf8.encode(k), `${k}\t${v}\n`];
  });
  return utf8.encode(lines.sort(([a], [b]) => Buffer.compare(a, b)).map(([, line]) => line).join(""));
}

export const rowsOf = (tsv: string): [string, string][] => tsv.split("\n").filter(Boolean).map((l) => {
  const cut = l.indexOf("\t");
  if (cut < 1) throw new PackError(`not a table line: ${l}`);
  return [l.slice(0, cut), l.slice(cut + 1)];
});

export function pack(r: Rules, files: Files = {}): Uint8Array {
  const sets: string[][] = [];
  const numbers = new Map<string, number>();
  const set = (any: string[]): number => {
    const key = any.join("\0");
    if (!numbers.has(key)) numbers.set(key, sets.push(any) - 1);
    return numbers.get(key)!;
  };
  const side = (x: Anchored) => ({ edge: x.edge, slots: x.slots.map((s) => ({ set: set(s.any), ...(s.star && { star: true }), ...(s.not && { not: true }) })) });
  const rule = (x: Rule) => ({ pairs: x.pairs, left: side(x.left), right: side(x.right) });
  const bad = r.accents.filter((a) => !r.vowels.has(a));
  if (bad.length > 0) throw new PackError(`accent letters without a stressed sound: ${bad.join(" ")}`);

  const words = new Map<string, string>();
  for (const [w, x] of rowsOf(files.exceptions ?? "")) words.set(w, x.startsWith("@") ? readWord(r, r.letters(x.slice(1))).join("") : x);
  for (const w of [...r.words.keys(), ...r.unstressed, ...r.letterNames.keys()]) words.set(w, readWord(r, w).join(""));

  const parts: Uint8Array[] = [];
  let size = 0;
  const part = (bytes: Uint8Array): [number, number] => { parts.push(bytes); size += bytes.length; return [size - bytes.length, bytes.length]; };
  const lexicon = files.lexicon === undefined ? null : rowsOf(files.lexicon);
  if ((lexicon === null) !== (r.splitOther === null)) throw new PackError("lexicon.tsv and the split section go together");
  if ((files.numbers === undefined) !== (r.numbers.length === 0)) throw new PackError("numbers.txt and the numbers section go together");

  const marks = (files.net?.shape.marks ?? []) as string[];
  const raw = [...new Set([...r.sounds.keys(), ...r.rules.flatMap((x) => x.pairs.flatMap(([from]) => [...from])), ...(lexicon ?? []).flatMap(([w]) => [...w]), ...((files.net?.shape.letters ?? []) as string[]), ...marks])]
    .filter((c) => (/^\p{L}$/u.test(c) || r.text.signs.includes(c)) && c !== CLITIC && c !== r.text.silent);
  const head = {
    text: {
      ...r.text, letters: raw, vowels: raw.filter((c) => vowelish(r, c)), signs: [...r.text.signs], keep: [...r.text.keep], join: [...r.text.join],
      hosts: [...r.text.hosts], split: [...r.text.split],
    },
    rules: r.rules.map(rule), after: r.after.map(rule), sets,
    sounds: Object.fromEntries([...r.sounds].map(([c, s]) => [c, {
      plain: s.plain.join(""), ...(s.stressed && { stressed: mark(s.stressed).join("") }), ...(s.inStressed && { in_stressed: s.inStressed.join("") }),
    }])),
    stress: { accents: r.accents, endings: r.stress.map((x) => [x.fromEnd, x.endings]), fallback: r.fallback, avoid: [...r.avoid] },
    links: [...r.links].sort((a, b) => Number(a.word === null) - Number(b.word === null)) // those of one word come first
      .map((x) => ({ word: x.word, last: x.last, next: x.next, to: x.to.join(""), next_to: x.nextTo })),
    names: Object.fromEntries([...r.letterNames].map(([c, name]) => [c, readWord(r, name).join("")])), spelled_without: [...r.spelledIfWithout],
    words: part(table(words)),
    split: lexicon && { at: part(table(lexicon.map(([w, x]) => [w, r.letters(x)]))), longest: Math.max(...lexicon.map(([w]) => [...w].length)), other: r.splitOther },
    net: files.net ? [{ ...files.net.shape, labels: files.net.shape.labels.map(r.letters) }, part(files.net.weights)] : null,
    numbers: files.numbers === undefined ? null : parseNumbers(r, files.numbers),
  };
  const text = utf8.encode(JSON.stringify(head));
  const out = new Uint8Array(4 + text.length + size);
  new DataView(out.buffer).setUint32(0, text.length, true);
  out.set(text, 4);
  let at = 4 + text.length;
  for (const p of parts) { out.set(p, at); at += p.length; }
  return out;
}

/** Whether a raw letter is a vowel, or is rewritten to one alone (ê is read as e). */
const vowelish = (r: Rules, c: string): boolean =>
  r.vowels.has(c) || r.rules.some((x) => x.pairs.some(([from, to]) => from === c && r.vowels.has(to)));
