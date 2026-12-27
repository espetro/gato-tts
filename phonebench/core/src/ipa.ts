// Rules about sound symbols that hold for every language. The same rules in Python: g2p/bench/sheet.py and g2p/review/make.py.
const VOWELS = new Set("aeiouyɑɐæʌəɜɛɪɔʊʏøœɨɯɤɚ");
const SAME: [RegExp, string][] = [
  [/[ˈˌː.‿˥˦˧˨˩ˀ|]/g, ""], [/[ɐɑ]/g, "a"], [/ɪ/g, "i"], [/ʊ/g, "u"], [/ɛ/g, "e"], [/ɔ/g, "o"], [/g/g, "ɡ"], [/ʦ/g, "ts"], [/ʣ/g, "dz"],
  [/ʧ/g, "tʃ"], [/ʤ/g, "dʒ"], [/ʨ/g, "tɕ"], [/ʥ/g, "dʑ"], [/ꭧ/g, "tʂ"], [/[ɾɹɻʀʁ]/g, "r"], [/[0-9_ ]/g, ""],
];

export type Sound = { sound: string; at: number };

export const isVowel = (sound: string): boolean => VOWELS.has(sound[0] ?? "");
export const hasLetter = (word: string): boolean => /[\p{Ll}\p{Lo}]/u.test(word);

/** The sounds of a word with their places. Marks after a letter belong to it, stress and tone are left out. */
export const sounds = (word: string): Sound[] =>
  [...word.matchAll(/\p{L}[\u0300-\u036fːʰʱ]*/gu)].filter((m) => !/^\p{Lm}/u.test(m[0])).map((m) => ({ sound: m[0], at: m.index }));

/** A broad form: two sounds with the same one are too close to call one of them a mistake. */
export const broad = (s: string): string => SAME.reduce((t, [a, b]) => t.replace(a, b), s.normalize("NFD").replace(/[\p{Mn}\p{Cf}]/gu, ""));

/** What somebody typed: an apostrophe is the stress mark. */
export const clean = (typed: string): string => typed.replace(/['’]/g, "ˈ").replace(/\s+/g, " ").trim();

/** The symbols of some readings, vowels first. */
export const symbols = (readings: Iterable<string>): string[] => {
  const all = new Set<string>();
  for (const r of readings) for (const c of r) if (!/[\s\p{P}]/u.test(c)) all.add(c);
  return [...all].sort((a, b) => Number(isVowel(b)) - Number(isVowel(a)) || (a < b ? -1 : 1));
};

/** Something to say that lets one symbol be heard, or nothing for a mark that has no sound of its own. */
export const alone = (symbol: string): string => {
  if (symbol === "\u0303") return "ˈa\u0303";
  if (!/[\p{Ll}\p{Lo}]/u.test(symbol)) return "";
  if (isVowel(symbol)) return `ˈ${symbol}`;
  return /[bdɡ]/.test(symbol) ? `${symbol}ˈa` : `ˈa${symbol}a`; // between vowels some languages make b d g soft
};

/** A symbol as it can stand alone: a mark above a letter gets a circle to sit on. */
export const standing = (symbol: string): string => (/^\p{M}/u.test(symbol) ? `◌${symbol}` : symbol);
