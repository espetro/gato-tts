// Builds dist/<language>.pack from packs/<language>: node src/build.ts [language ...]
import { existsSync, mkdirSync, readFileSync, readdirSync, writeFileSync } from "node:fs";
import { parse } from "smol-toml";
import { pack, type Files } from "./compile.ts";
import { GAP, PackError, finish, parseRules, readWord, typed, type Rules } from "./rules.ts";

const root = new URL("../", import.meta.url);
const ALLOWED = new Set(["Apache-2.0", "MIT", "BSD-2-Clause", "BSD-3-Clause", "ISC", "CC0-1.0", "CC-BY-4.0", "Unlicense", "Unicode-3.0", "ODC-By-1.0", "public-domain"]);
/** These ask for their text and copyright line in every copy: `text` names the file in licences/. */
const WITH_TEXT = new Set(["MIT", "BSD-2-Clause", "BSD-3-Clause", "ISC", "Unicode-3.0"]);

/** Refuses a pack whose data we may not ship. The list says what is allowed, so an unknown licence is refused too. */
export function checkSources(meta: Record<string, unknown>): void {
  const sources = meta.sources;
  if (!Array.isArray(sources) || sources.length === 0) throw new PackError("pack.toml lists no [[sources]]");
  for (const s of sources as Record<string, unknown>[]) {
    if (typeof s.name !== "string" || typeof s.used_for !== "string") throw new PackError("a source needs a name and used_for");
    if (typeof s.license !== "string" || s.license === "") throw new PackError(`source "${s.name}" has no license`);
    if (!ALLOWED.has(s.license)) throw new PackError(`source "${s.name}": license ${s.license} is not on the allowed list`);
    if (WITH_TEXT.has(s.license) && !existsSync(new URL(`licences/${String(s.text)}`, root))) throw new PackError(`source "${s.name}": ${s.license} needs text, a file in licences/`);
  }
}

export function checkExamples(r: Rules): void {
  const wrong = r.examples.flatMap((e) => {
    const got = finish(r, readWord(r, typed(r, e.word))).replaceAll(" ", GAP);
    return got === e.ipa ? [] : [`line ${e.line}: ${e.word} should be ${e.ipa}, is ${got}`];
  });
  if (wrong.length > 0) throw new PackError(wrong.join("\n"));
}

export function checkPhones(r: Rules, meta: Record<string, unknown>): void {
  const declared = new Set(String(meta.phones ?? "").split(/\s+/).flatMap((p) => [...p]));
  const used = [...r.sounds.values()].flatMap((s) => [...s.plain, ...(s.stressed ?? []), ...(s.inStressed ?? [])]).concat([...r.words.values()].filter((w) => !w.startsWith("@")).flatMap((w) => [...w]));
  // A phone that only decides about its neighbours, such as the silent t of petit, has a last rule that takes it away.
  const passing = new Set(r.after.filter((x) => x.left.slots.length + x.right.slots.length === 0 && !x.left.edge && !x.right.edge).flatMap((x) => x.pairs.map(([from]) => from)));
  for (const [, to] of r.after.flatMap((x) => x.pairs)) used.push(...to);
  const extra = [...new Set(used)].filter((p) => !declared.has(p) && !passing.has(p) && !"°_ ".includes(p));
  if (extra.length > 0) throw new PackError(`phones missing from pack.toml: ${extra.join(" ")}`);
}

const read = (language: string, name: string): string => readFileSync(new URL(`packs/${language}/${name}`, root), "utf8");

/** The rules and data of a pack, with those of the pack it extends. */
export function load(language: string): { rules: Rules; meta: Record<string, unknown> } {
  const meta = parse(read(language, "pack.toml")) as Record<string, unknown>;
  if (meta.language !== language) throw new PackError(`pack.toml says language ${String(meta.language)}`);
  checkSources(meta);
  if (meta.extends === undefined) return { rules: parseRules(read(language, "rules.txt")), meta };
  const parent = String(meta.extends);
  const above = parse(read(parent, "pack.toml")) as Record<string, unknown>;
  if (above.extends !== undefined) throw new PackError(`${parent} extends another pack itself; one level only`);
  checkSources(above);
  return { rules: parseRules(read(language, "rules.txt"), read(parent, "rules.txt")), meta };
}

/** What has to go along with a built pack: its sources, and the licence texts they ask for. */
export function notice(language: string, meta: Record<string, unknown>): string {
  const above = meta.extends === undefined ? [] : (parse(read(String(meta.extends), "pack.toml")).sources as Record<string, string>[]);
  const sources = [...(meta.sources as Record<string, string>[]), ...above];
  const lines = new Set(sources.map((s) => `- ${s.name}. Licence: ${s.license}. Used for ${s.used_for}.${s.credit ? ` ${s.credit}` : ""}`));
  const texts = new Set([...sources.flatMap((s) => (s.text ? [s.text] : [])), "g2p.wasm.txt", "unicode.txt"]);
  return [`The ${language} language pack is under Apache-2.0. It was made with:\n`, ...lines,
    ...[...texts].map((t) => `\n${"=".repeat(20)} ${t}\n\n${readFileSync(new URL(`licences/${t}`, root), "utf8").trim()}`)].join("\n") + "\n";
}

/** The other files of a pack. A pack that extends another one takes its number rules too. */
export function files(language: string, meta: Record<string, unknown>): Files {
  const at = (name: string, from = language): URL | null => {
    const url = new URL(`packs/${from}/${name}`, root);
    return existsSync(url) ? url : null;
  };
  const text = (url: URL | null): string | undefined => (url ? readFileSync(url, "utf8") : undefined);
  const shape = text(at("net.json"));
  return {
    numbers: text(at("numbers.txt") ?? (meta.extends === undefined ? null : at("numbers.txt", String(meta.extends)))),
    exceptions: text(at("exceptions.tsv")),
    lexicon: text(at("lexicon.tsv")),
    ...(shape !== undefined && { net: { shape: JSON.parse(shape), weights: new Uint8Array(readFileSync(at("net.bin")!)) } }),
  };
}

export function build(language: string): Uint8Array {
  const { rules, meta } = load(language);
  checkPhones(rules, meta);
  checkExamples(rules);
  return pack(rules, files(language, meta));
}

if (import.meta.main) {
  mkdirSync(new URL("dist/", root), { recursive: true });
  const languages = process.argv.length > 2 ? process.argv.slice(2) : readdirSync(new URL("packs/", root));
  for (const language of languages) {
    const bytes = build(language);
    writeFileSync(new URL(`dist/${language}.pack`, root), bytes);
    writeFileSync(new URL(`dist/${language}.NOTICE`, root), notice(language, load(language).meta));
    console.log(language, bytes.length, "bytes");
  }
}
