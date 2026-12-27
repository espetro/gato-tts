// The way each voice was trained to read our symbols. The voices ship the same rules in Python.
const letter = (without = "") => (without ? `(?![${without}])` : "") + "[\\p{L}\\p{N}_]";
const after = (without: string) => `(?:(?<=${letter(without)})|(?<=${letter(without)} ))(ˈ?)`;

const diphthongs = (s: string) => s.replaceAll("aj", "I").replaceAll("aw", "W").replace(/ej(?![aeiouəɛɔˈ])/g, "A");
/** b d g between vowels are soft in Spanish and Catalan. */
const soften = (s: string, hardG: string) =>
  s.replace(new RegExp(`${after("mn")}b`, "gu"), "$1β").replace(new RegExp(`${after("mnl")}d(?=${letter()})`, "gu"), "$1ð").replace(new RegExp(`${after(hardG)}ɡ`, "gu"), "$1ɣ");
const spelled = (pairs: [string, string][]) => (s: string) => pairs.reduce((t, [a, b]) => t.replaceAll(a, b), s);

const english = (ipa: string) => {
  const V = "aeiouæɑɔəɛɜɪʊʌIWAOY";
  return spelled([["aɪ", "I"], ["aʊ", "W"], ["eɪ", "A"], ["oʊ", "O"], ["ɔɪ", "Y"]])(ipa)
    .replace(new RegExp(`(?<=[${V}ɹ])t(?=[əɪiɚO])(?!ən)`, "gu"), "T")
    .replace(new RegExp(`(?<=${letter(`${V}ˈˌɹ`)})əl(?![${V}ˈˌ])`, "gu"), "ᵊl");
};

const RULES: Record<string, (ipa: string) => string> = {
  es: (s) => soften(diphthongs(s), "mn").replace(/n(?=ɡ)/g, "ŋ").replace(new RegExp(`e(?=[nŋ]${letter("aeiouˈjw")})`, "gu"), "ɛ"),
  ca: (s) => soften(diphthongs(s), "mnŋ"),
  en: english,
  de: spelled([["aɪ", "I"], ["aʊ", "W"], ["ɔʏ", "Y"], ["ɔɪ", "Y"]]),
};

/** Only marks that the voices know: a spaced dash is a pause, any other joins two words. */
const plain = (s: string) =>
  s.replace(/(?:^|\s+)-+(?:\s+|$)/g, ", ").replace(/['%$€¿¡]/g, "").replace(/[-‿]/g, " ").replace(/([,.;:?!…])\s*,(?=\s|$)/g, "$1").replace(/\s+(?=[,.;:?!…])/g, "").replace(/\s+/g, " ").trim().replace(/^, /, "");

export const toVoice = (language: string, ipa: string): string => (RULES[language] ?? ((s: string) => s))(plain(ipa));
