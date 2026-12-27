// The rule file of a language pack: parsing, and a plain interpreter that defines what the rules mean.
//
// Every rule rewrites the lower-case word, in file order. Private letters, written {name}, hold a decision
// ("this c is a θ"), so later rules and the sound table can use it. The engine must agree with `readWord`
// below: test/packs.test.ts compares the two.

/** The phone of a silent vowel. The engine removes it. */
export const NO_SOUND = "°";

/** Marks the joined side of a clitic. A letter to Unicode, so it stays in the word. */
export const CLITIC = "ˑ";

/** One position of a context: one of these strings. star: any number of them, also none. not: one letter that is none of them. */
export type Slot = { any: string[]; star: boolean; not: boolean };
export type Anchored = { edge: boolean; slots: Slot[] };
export type Rule = { line: number; pairs: [string, string][]; left: Anchored; right: Anchored };
/** stressed: for a vowel, its phones under stress. inStressed: for a consonant, its phones after the stressed vowel. */
export type Sound = { plain: string[]; stressed: string[] | null; inStressed: string[] | null };
/** The last phone of a word before a phone of the next word. word: only this word. nextTo: the next phone changes too. */
export type Link = { word: string | null; last: string; next: string[]; to: string[]; nextTo: string | null };
export type StressRule = { fromEnd: number; endings: string[] };
export type Example = { line: number; word: string; ipa: string };
export type Rules = {
  sets: Map<string, string[]>;
  rules: Rule[];
  sounds: Map<string, Sound>;
  vowels: Set<string>;
  accents: string[];
  stress: StressRule[];
  /** Where stress falls without an accent or a listed ending. "start" is the second vowel, but never the last one. */
  fallback: "last" | "second" | "start" | "none";
  /** Weak vowels: with fallback "second", stress moves from one of these to the last vowel. */
  avoid: Set<string>;
  words: Map<string, string>;
  unstressed: string[];
  letterNames: Map<string, string>;
  spelledIfWithout: Set<string>;
  links: Link[];
  /** Rules on the finished phones of a stretch of words, with a space between words. */
  after: Rule[];
  /** The text section: how a sentence is cleaned and its clitics marked (engine/src/lib.rs reads it). */
  text: { keep: string; signs: string; apart: boolean; replace: [string, string][]; join: string; silent: string; proclitics: string[]; enclitics: string[]; hosts: string; split: string; attach: string[] };
  /** The lines of the numbers section, for src/numbers.ts. */
  numbers: { line: number; key: string; value: string }[];
  /** The price of a letter that the word list for splitting text does not have. */
  splitOther: number | null;
  examples: Example[];
  /** Whole texts with their phones, for the engine only: numbers, splits and nets are not in the interpreter. */
  texts: Example[];
  /** The letters of a string in the notation of the rule file, with private letters as {name}. */
  letters: (text: string) => string;
};

const VOWEL_PHONES = new Set("aeiouɛɔəɨʉɯɪʊæɑɒʌøœyɐʏɵɘɜɞɶɤ");
export const isVowelPhone = (p: string): boolean => VOWEL_PHONES.has(p);
/** In a link: the two words become one, "ez da" is esta. */
export const JOIN = "‿";
/** Printed as a space: a spelled word such as "km" has one name per letter. */
export const GAP = "_";

export class PackError extends Error {}

/** U+200C in a rule file stands for that character, for those that cannot be seen. */
const codes = (s: string): string => s.replace(/U\+([0-9A-F]{4,5})/g, (_, x: string) => String.fromCodePoint(parseInt(x, 16)));

class Privates {
  // Private Use Area letters. The engine lower-cases and normalises words, and neither changes these.
  readonly codes = new Map<string, string>();
  of(name: string): string {
    let c = this.codes.get(name);
    if (c === undefined) this.codes.set(name, (c = String.fromCharCode(0xe200 + this.codes.size)));
    return c;
  }
  /** "{ll}a" to its letters, one string per letter. */
  letters(text: string, line: number): string[] {
    const out: string[] = [];
    for (const m of text.matchAll(/\{([^{}\s]+)\}|([{}])|([\s\S])/gu)) {
      if (m[2] !== undefined) throw new PackError(`line ${line}: unmatched brace in ${text}`);
      out.push(m[1] !== undefined ? this.of(m[1]) : m[3]!);
    }
    return out;
  }
}

/** parent: the rules of the pack that this one extends. They run first; sounds and words given again here replace theirs. */
export function parseRules(source: string, parent = ""): Rules {
  if (/^apart = yes$/m.test(source)) source = source.normalize("NFD"); // the rules see letters, so syllables in the file are letters too
  const own = parent === "" ? 0 : parent.split("\n").length;
  const given = new Set<string>();
  const names = new Privates();
  const r: Rules = {
    sets: new Map(), rules: [], sounds: new Map(), vowels: new Set(), accents: [], stress: [], fallback: "last", avoid: new Set(), words: new Map(),
    unstressed: [], letterNames: new Map(), spelledIfWithout: new Set(), links: [], after: [], numbers: [], splitOther: null,
    text: { keep: " 0123456789", signs: "", apart: false, replace: [], join: "", silent: "", proclitics: [], enclitics: [], hosts: "", split: "", attach: [] }, examples: [], texts: [],
    letters: (text) => names.letters(text, 0).join(""),
  };
  let section = "";
  const fail = (line: number, why: string): never => { throw new PackError(`line ${line}: ${why}`); };

  const set = (name: string, line: number): string[] => r.sets.get(name) ?? fail(line, `unknown set <${name}>`);
  const list = (text: string, line: number): string[] =>
    text.split(/\s+/).filter(Boolean).flatMap((t) => {
      // "c<V>d" is one item per vowel.
      return t.split(/(<\w+>)/).filter(Boolean).reduce((all: string[], part) => {
        const m = /^<(\w+)>$/.exec(part);
        const next = m ? set(m[1]!, line) : [names.letters(part, line).join("")];
        return all.flatMap((a) => next.map((b) => a + b));
      }, [""]);
    });
  // "<V>s#": a set, the letter s, the word edge. "<V>*": any number from the set. "<^V>": a letter outside the set.
  const context = (text: string, side: "left" | "right", line: number): Anchored => {
    let edge = false;
    let rest = text;
    if (side === "left" && rest.startsWith("#")) { edge = true; rest = rest.slice(1); }
    if (side === "right" && rest.endsWith("#")) { edge = true; rest = rest.slice(0, -1); }
    if (rest.includes("#")) fail(line, "# belongs at the outer edge of a context");
    const slots: Slot[] = [];
    for (const part of rest.split(/(<\^?\w+>\*?)/).filter(Boolean)) {
      const m = /^<(\^?)(\w+)>(\*?)$/.exec(part);
      if (m) slots.push({ any: set(m[2]!, line), star: m[3] !== "", not: m[1] !== "" });
      else for (const c of names.letters(part, line)) slots.push({ any: [c], star: false, not: false });
    }
    return { edge, slots };
  };
  // A set at the start of a left context may list whole beginnings, "#ser": these make a second rule with the word edge.
  const edges = (rule: Rule): Rule[] => {
    const first = rule.left.slots[0];
    const whole = first?.any.filter((x) => x.startsWith("#")) ?? [];
    if (rule.left.slots.slice(1).concat(rule.right.slots).some((x) => x.any.some((y) => y.length > 1 && y.includes("#")))) fail(rule.line, "a set with # can only start a left context");
    if (whole.length === 0) return [rule];
    if (first!.not || first!.star || rule.left.edge) fail(rule.line, "a set with # stands alone at the start of a left context");
    const with_ = (any: string[], edge: boolean): Rule => ({ ...rule, left: { edge, slots: [{ ...first!, any }, ...rule.left.slots.slice(1)] } });
    const rest = first!.any.filter((x) => !x.startsWith("#"));
    return [with_(whole.map((x) => x.slice(1)), true), ...(rest.length > 0 ? [with_(rest, false)] : [])];
  };
  const examples = (text: string | undefined, line: number): void => {
    for (const pair of (text ?? "").split(",").map((x) => x.trim()).filter(Boolean)) {
      const m = /^(\S+) (.+)$/.exec(pair) ?? fail(line, `example "${pair}" is not "word ipa"`);
      r.examples.push({ line, word: m[1]!, ipa: m[2]! });
    }
  };

  (parent === "" ? source : `${parent}\n${source}`).split("\n").forEach((raw, i) => {
    const line = i < own ? i + 1 : i + 1 - own; // the parent's lines are checked in its own build
    if (i === own) { section = ""; given.clear(); }
    const text = raw.replace(/(^|\s)\/\/.*$/, "").trim();
    if (!text) return;
    const head = /^\[(\w+)\]$/.exec(text);
    if (head) { section = head[1]!; return; }
    const cut = text.indexOf(" | ");
    const body = (cut < 0 ? text : text.slice(0, cut)).trim();
    if (i >= own) examples(cut < 0 ? undefined : text.slice(cut + 3), line);
    const eq = body.split(/\s+=\s+|\s+=$/);
    const two = (): [string, string] => eq.length === 2 ? [eq[0]!, eq[1]!] : fail(line, `expected "x = y"`);
    switch (section) {
      case "sets": { const [k, v] = two(); r.sets.set(k, list(v, line)); break; }
      case "rules":
      case "after": { // "+" in an after rule is the space between two words
        const m = /^(.+?) ->(.*?)(?: \/ (\S*)_(\S*))?$/.exec(body) ?? fail(line, `not a rule: ${body}`);
        const from = list(m[1]!, line).map((x) => (x === "0" ? "" : x)); // "0 -> x" puts a letter in
        const to = m[2]!.trim() === "" ? [""] : list(m[2]!, line).map((x) => (x === "0" ? "" : x));
        if (to.length !== from.length && to.length !== 1) fail(line, "one target, or one per source");
        const pairs = from.map((f, k): [string, string] => [f, to.length === 1 ? to[0]! : to[k]!]);
        const rule = { line, pairs, left: context(m[3] ?? "", "left", line), right: context(m[4] ?? "", "right", line) };
        if (section === "rules") { r.rules.push(...edges(rule)); break; }
        const spaced = (x: string): string => x.replaceAll("+", " ");
        for (const side of [rule.left, rule.right]) for (const slot of side.slots) slot.any = slot.any.map(spaced);
        r.after.push({ ...rule, pairs: pairs.map(([f, t]) => [spaced(f), spaced(t)]) });
        break;
      }
      case "sounds": {
        const [k, v] = two();
        const phones = (x: string): string[] => (x === "0" ? [] : [...x.replace(/\s+/g, "")]);
        const silent = /^(.+) \/ (.+) in stressed syllable$/.exec(v);
        const [plain, stressed] = (silent ? [silent[1]!] : v.split(" / ")).map(phones);
        for (const letter of list(k, line)) {
          if (given.has(letter)) fail(line, `second sound for ${k}`);
          given.add(letter);
          r.vowels.delete(letter);
          r.sounds.set(letter, { plain: plain!, stressed: stressed ?? null, inStressed: silent ? phones(silent[2]!) : null });
          if (stressed) r.vowels.add(letter);
        }
        break;
      }
      case "stress": {
        if (body.startsWith("accent ")) { r.accents.push(...list(body.slice(7), line)); break; }
        if (body.startsWith("avoid ")) { for (const c of list(body.slice(6), line)) r.avoid.add(c); break; }
        const m = /^(none|(last|second|third|fourth)(?: (from start)| if ends in (.+))?)$/.exec(body) ?? fail(line, `not a stress rule: ${body}`);
        if (m[4]) r.stress.push({ fromEnd: ["last", "second", "third", "fourth"].indexOf(m[2]!) + 1, endings: list(m[4], line) });
        else if (body === "second from start") r.fallback = "start";
        else if (body === "none" || body === "last" || body === "second") r.fallback = body;
        else fail(line, `not a stress rule: ${body}`);
        break;
      }
      case "words": { // "flor(s) = flˈɔ(s)" is two words; "@" reads the word as another spelling
        const [k, v] = two();
        const read = v.startsWith("@") ? "@" + names.letters(v.slice(1), line).join("") : v;
        if (k.includes("(") !== v.includes("(")) fail(line, "( ) must stand on both sides");
        for (const word of k.split(/\s+/)) {
          r.words.set(word.replace(/\(.*\)/, ""), read.replace(/\(.*\)/, ""));
          if (word.includes("(")) r.words.set(word.replace(/[()]/g, ""), read.replace(/[()]/g, ""));
        }
        break;
      }
      // Words written with the accents that the usual spelling leaves out: "sàbato" says how to read sabato.
      case "accented": for (const w of body.split(/\s+/)) {
        const plain = w.normalize("NFD").replace(/[\u0300-\u0302]/g, "").normalize("NFC");
        if (plain === w) fail(line, `${w} has no accent`);
        r.words.set(plain, "@" + w);
      } break;
      case "links": {
        const m = /^(?:(\S+): )?(.+?) -> (\S+) \/ _ ([^>]+?)(?: -> (\S+))?$/.exec(body) ?? fail(line, `not a link: ${body}`);
        const last = m[2]!.split(/\s+/), to = [...m[3]!], next = m[4]!.split(/\s+/);
        const link = { word: m[1] ?? null, next, nextTo: m[5] ?? null };
        if (last.length === 1) r.links.push({ ...link, last: last[0]!, to });
        else if (to.length !== last.length) fail(line, "one target phone per phone");
        else last.forEach((x, k) => r.links.push({ ...link, last: x, to: [to[k]!] }));
        break;
      }
      case "text": {
        const [k, v] = two();
        if (k === "keep") r.text.keep += v;
        else if (k === "signs") r.text.signs += codes(v).replaceAll(" ", ""); // belong to a word like letters
        else if (k === "apart") r.text.apart = v === "yes"; // 한 is ㅎ ㅏ ㄴ
        else if (k === "join") r.text.join = v;
        else if (k === "split") r.text.split = v; // these marks are a space between two words
        else if (k === "attach") r.text.attach.push(...v.split(/\s+/)); // read as one word with the next: Polish w, z
        else if (k === "silent") r.text.silent = v; // a vowel without sound, for words that have none (dvd)
        else if (k === "hosts") r.text.hosts = v;
        else if (k === "proclitics") r.text.proclitics.push(...v.split(/\s+/));
        else if (k === "enclitics") r.text.enclitics.push(...v.split(/\s+/));
        else if (k.startsWith("replace ")) for (const x of k.slice(8).split(/\s+/)) r.text.replace.push([codes(x), v === "space" ? " " : codes(v)]);
        else fail(line, `unknown text field ${k}`);
        break;
      }
      case "numbers": {
        const [key, value] = eq.length === 1 ? [body, ""] : two();
        r.numbers.push({ line, key: codes(key), value: codes(value) });
        break;
      }
      case "split": {
        const [k, v] = two();
        if (k !== "other" || !(Number(v) > 0)) fail(line, `expected "other = price"`);
        r.splitOther = Number(v);
        break;
      }
      case "texts": {
        const m = /^(.+?) => (.+)$/.exec(body) ?? fail(line, `not "text => ipa"`);
        if (i >= own) r.texts.push({ line, word: m[1]!, ipa: m[2]! });
        break;
      }
      case "unstressed": r.unstressed.push(...body.split(/\s+/)); break;
      case "letters": {
        const [k, v] = two();
        if (k === "vowels") for (const c of list(v, line)) r.spelledIfWithout.add(c);
        else r.letterNames.set(k, v);
        break;
      }
      case "tests": if (i >= own) examples(body, line); break;
      default: fail(line, `text outside a known section`);
    }
  });
  const { silent } = r.text;
  if (silent) for (const [w, x] of [...r.words]) if (![...w].some((c) => r.vowels.has(c))) r.words.set(w + silent, x);
  // The text step marks a clitic on its joined side: "l'home" is lˑ home, "anar-se" is anarˑ ˑse.
  for (const w of r.text.proclitics) if (!r.words.has(w + CLITIC)) r.words.set(w + CLITIC, [...w].flatMap((c) => r.sounds.get(c)?.plain ?? fail(0, `no sound for ${c}`)).join(""));
  for (const w of r.text.enclitics) { const x = r.words.get(w); if (x === undefined) r.unstressed.push(CLITIC + w); else r.words.set(CLITIC + w, x); }
  for (const a of r.text.attach) for (const w of [...r.unstressed]) r.unstressed.push(a + CLITIC + w);
  return r;
}

/** The phones of one word on its own, as the engine prints them. */
export function finish(r: Rules, phones: string[]): string {
  return r.after.reduce(applyRule, phones.join("")).replaceAll(NO_SOUND, "").replaceAll(GAP, " ");
}

/** Whether the context matches s outward from position at (left: the letters before it, right: from it on). */
function matches(s: string, at: number, x: Anchored, side: "left" | "right"): boolean {
  const right = side === "right";
  const ends = (slot: Slot, i: number): number[] => { // where i can move over this slot
    const hits = slot.any.filter((a) => (right ? s.startsWith(a, i) : i >= a.length && s.startsWith(a, i - a.length)));
    if (!slot.not) return hits.map((a) => (right ? i + a.length : i - a.length));
    return hits.length > 0 || i === (right ? s.length : 0) ? [] : [right ? i + 1 : i - 1];
  };
  const go = (k: number, i: number): boolean => {
    if (k === x.slots.length) return !x.edge || i === (right ? s.length : 0);
    const slot = x.slots[right ? k : x.slots.length - 1 - k]!;
    if (!slot.star) return ends(slot, i).some((j) => go(k + 1, j));
    for (let n = 0; n < 64; n++) {
      if (go(k + 1, i)) return true;
      const [j] = ends(slot, i);
      if (j === undefined || j === i) return false;
      i = j;
    }
    return false;
  };
  return go(0, at);
}

/** A typed word as the text step hands it to the rules. */
export const typed = (r: Rules, word: string): string => r.text.replace.reduce((s, [from, to]) => s.replaceAll(from, to), r.text.apart ? word.normalize("NFD") : word);

/** One rule on every place of s at once: contexts see the word as it was before the rule. */
export function applyRule(s: string, rule: Rule): string {
  let out = "";
  let i = 0;
  outer: while (i <= s.length) {
    for (const [from, to] of rule.pairs) {
      if (s.startsWith(from, i) && matches(s, i, rule.left, "left") && matches(s, i + from.length, rule.right, "right")) {
        out += to;
        i += from.length;
        if (from === "") break; // a letter is put in, the next one stays
        continue outer;
      }
    }
    out += s[i++] ?? "";
  }
  return out;
}

export function rewrite(r: Rules, word: string): string {
  return r.rules.reduce(applyRule, word);
}

/** The stressed position in the rewritten word, or -1. */
export function stressAt(r: Rules, s: string): number {
  const vowels = [...s].flatMap((c, i) => (r.vowels.has(c) ? [i] : []));
  const n = vowels.length;
  const accent = vowels.findLast((i) => r.accents.includes(s[i]!));
  if (accent !== undefined) return accent;
  if (n === 0 || r.fallback === "none") return -1;
  if (n === 1) return vowels[0]!;
  const rule = r.stress.find((x) => n >= x.fromEnd && x.endings.some((e) => s.endsWith(e)));
  if (rule) return vowels[n - rule.fromEnd]!;
  if (r.fallback === "start") return vowels[n === 2 ? 0 : 1]!;
  const weak = (i: number): boolean => r.avoid.has(s[i]!);
  return vowels[r.fallback === "last" || (weak(vowels[n - 2]!) && !weak(vowels[n - 1]!)) ? n - 1 : n - 2]!;
}

export function mark(phones: string[]): string[] {
  const v = phones.findIndex(isVowelPhone);
  return v < 0 || phones.includes("ˈ") ? phones : [...phones.slice(0, v), "ˈ", ...phones.slice(v)];
}

function guess(r: Rules, word: string, stressed: boolean): string[] {
  const s = rewrite(r, word);
  const q = stressed ? stressAt(r, s) : -1;
  let syllable = -1; // consonants belong to the vowel before them, as in the compiled model
  return [...s].flatMap((c, i) => {
    if (r.vowels.has(c)) syllable = i;
    const sound = r.sounds.get(c);
    if (!sound) throw new PackError(`"${word}": no sound for letter ${c} (U+${c.codePointAt(0)!.toString(16)})`);
    if (i === q) return mark(sound.stressed!);
    return q >= 0 && syllable === q && sound.inStressed ? sound.inStressed : sound.plain;
  });
}

/** The phones of one lower-case word. */
export function readWord(r: Rules, word: string): string[] {
  const listed = r.words.get(word);
  if (listed !== undefined) return listed.startsWith("@") ? readWord(r, listed.slice(1)) : [...listed];
  const sounds = (w: string): string[] => guess(r, w, true).filter((p) => p !== NO_SOUND);
  if (r.text.silent !== "" && ![...word].some((c) => c === CLITIC || r.vowels.has(c))) return sounds(word + r.text.silent);
  if (r.unstressed.includes(word)) return guess(r, word, false);
  const name = r.letterNames.get(word);
  if (name !== undefined) return readWord(r, name);
  if (r.letterNames.size > 0 && (word.length > 1 || r.letterNames.has(word)) && ![...word].some((c) => r.spelledIfWithout.has(c))) {
    return [...word].flatMap((c, i) => [...(i ? [GAP] : []), ...readWord(r, r.letterNames.get(c) ?? c)]);
  }
  return sounds(word);
}
