// The rule-based number formats of CLDR (common/rbnf/<language>.xml, https://unicode.org/reports/tr35/tr35-numbers.html)
// as data for engine/src/number.rs. packs/<language>/numbers.txt holds their text.
import { PackError, type Rules } from "./rules.ts";

type Part = string | [string, number] | [Part[], Part[]] | [string, string, string];
type Rule = { base: number; divisor: number; parts: Part[] };

export function parseNumbers(r: Rules, source: string): Record<string, unknown> {
  const names = new Map<string, number>();
  const texts: string[][] = [];
  for (const raw of source.split("\n")) {
    const line = raw.trim();
    const head = /^(%+[\w-]+):$/.exec(line);
    if (head) { names.set(head[1]!, texts.length); texts.push([]); } else if (line && !line.startsWith("//")) (texts.at(-1) ?? []).push(line);
  }
  const index = (name: string): number => {
    const i = names.get(name);
    if (i === undefined) throw new PackError(`numbers.txt has no rule set ${name}`);
    return i;
  };
  // CLDR marks word parts with soft hyphens and zero-width spaces.
  const clean = (s: string): string => s.replace(/[\u00ad\u200b]/g, "");

  const parts = (text: string, own: number): Part[] => {
    const out: Part[] = [];
    let rest = text;
    while (rest !== "") {
      const plural = /^\$\((?:cardinal|ordinal),([^)]*)\)\$/.exec(rest);
      const sub = /^(<|>>>|>|=)(%+[\w-]+|[#,.0]+)?(<|>|=|)/.exec(rest);
      if (plural) {
        const forms = Object.fromEntries([...plural[1]!.matchAll(/(\w+)\{([^}]*)\}/g)].map((m) => [m[1]!, clean(m[2]!)]));
        const other = forms.other ?? "";
        out.push([forms.one ?? other, forms.few ?? other, other]);
        rest = rest.slice(plural[0].length);
      } else if (rest[0] === "[") {
        const end = rest.indexOf("]");
        const [some, none = ""] = rest.slice(1, end).split("|");
        out.push([parts(some!, own), parts(none, own)]);
        rest = rest.slice(end + 1);
      } else if (sub) {
        const what = sub[1] === "<" ? "q" : sub[1] === "=" ? "w" : sub[1] === ">>>" ? "p" : "r";
        const target = sub[2] ?? "";
        out.push([what, target.startsWith("%") ? index(target) : own]);
        rest = rest.slice(what === "p" ? 3 : sub[0].length);
      } else {
        const text = /^[^<>=$[]+|^[$]/.exec(rest)![0];
        out.push(clean(text));
        rest = rest.slice(text.length);
      }
    }
    return out;
  };

  const minus: string[] = [];
  const sets = texts.map((lines, own) => lines.flatMap((line): Rule[] => {
    const m = /^([^:]+):\s*(.*);$/.exec(line);
    if (!m) throw new PackError(`numbers.txt: not a rule: ${line}`);
    const text = m[2]!.replace(/^'/, "");
    if (m[1] === "-x") minus.push(clean(text.replace(/>.*$/, "")).trim());
    const key = /^(\d+)(?:\/(\d+))?(>*)$/.exec(m[1]!);
    if (!key || /=[#0]/.test(text)) return []; // fractions and negative numbers are read by the engine itself
    const base = Number(key[1]), radix = Number(key[2] ?? 10);
    let divisor = 1;
    while (divisor * radix <= base) divisor *= radix;
    for (const _ of key[3]!) divisor = Math.max(1, divisor / radix);
    return [{ base, divisor, parts: parts(text, own) }];
  }));
  // A set may start above 0 because it is only used for a remainder.
  for (const rules of sets) if (rules[0]?.base !== 0) rules.unshift({ base: 0, divisor: 1, parts: [] });

  type Roman = { word: string; after: boolean; set: number; upto: number; beyond: number };
  type Time = { after: string; hour: number; join: string; minute: number; zero: string };
  type Dates = { day: number; join: string; year: number; months: string[] };
  type Fraction = { of: number; set: number; forms: string[] };
  const more: { last?: boolean; pairs?: boolean; romans?: Roman[]; after?: [string, number][]; times?: Time[]; dates?: Dates[]; spell?: [string, string][]; fractions?: Fraction[] } = {}; // left out of the pack where unused
  let months: string[] = [];
  // "one|more", or "one|few|many|fraction" as in Polish.
  const forms = (texts: string[]): string[] => {
    const [one = "", two = one, three, four = three] = texts;
    return three === undefined ? [one, two] : [one, two, three, four!];
  };
  const out = { sets, cardinal: -1, year: null as number[] | null, ordinals: [] as [string, number][], before: [] as [string, number][], counters: [] as [string, number][], group: "", point: [] as [string, string][], minus: minus[0] ?? "", units: [] as [string, string, string][], cents: [] as [string, string, string, string][], ahead: [] as [string, string][], digits: [] as string[], solid: false };
  for (const { line, key, value } of r.numbers) {
    const [word, ...rest] = key.split(/\s+/);
    const fail = (): never => { throw new PackError(`line ${line}: not a number setting: ${key}`); };
    if (key === "cardinal") out.cardinal = index(value);
    else if (key === "year") { const [name, from, to] = value.split(/\s+/); out.year = [index(name!), Number(from), Number(to)]; }
    else if (word === "ordinal") for (const x of rest) out.ordinals.push([x, index(value)]);
    else if (word === "before") for (const x of rest) out.before.push([x, index(value)]);
    else if (word === "counter") for (const x of rest) out.counters.push([x.normalize("NFC"), index(value)]);
    else if (key === "group") out.group = value.replaceAll(" ", "").replace("space", " ");
    else if (word === "point") for (const x of rest) out.point.push([x, value]);
    else if (key === "minus") out.minus = value;
    else if (word === "unit") { const f = forms(value.split("|")); for (const x of rest) out.units.push([x, ...f] as [string, string, string]); }
    else if (word === "cents") { const [and, ...f] = value.split("|"); for (const x of rest) out.cents.push([x, and!, ...forms(f)] as [string, string, string, string]); }
    else if (word === "after") for (const x of rest) (more.after ??= []).push([x.normalize("NFC"), index(value)]);
    else if (word === "time" || word === "time-after") {
      const [hour, join = "", minute = hour, zero = ""] = value.split("|").map((x) => x.trim());
      for (const after of word === "time" ? [""] : rest) (more.times ??= []).push({ after, hour: index(hour!), join, minute: index(minute || hour!), zero });
    }
    else if (key === "months") months = value.split("|").map((x) => x.trim());
    else if (key === "date") {
      const [day, join = "", year = day] = value.split("|").map((x) => x.trim());
      if (months.length !== 12) throw new PackError(`line ${line}: a date needs twelve months before it`);
      more.dates = [{ day: index(day!), join, year: index(year!), months }];
    }
    else if (word === "spell" && rest.length === 1) (more.spell ??= []).push([rest[0]!, value]);
    else if (word === "fraction" && rest.length === 1) {
      const [, set, names] = /^(%[\w-]+)\s+(.+)$/.exec(value) ?? fail();
      (more.fractions ??= []).push({ of: Number(rest[0]), set: index(set!), forms: forms(names!.split("|")) });
    }
    else if (key === "price" && value === "sign last") more.last = true;
    else if (key === "decimals" && value === "pairs") more.pairs = true;
    else if (word === "roman-after" || word === "roman-before") {
      const [set, upto = "39", beyond = set] = value.split(/\s+/);
      for (const x of rest) (more.romans ??= []).push({ word: x.normalize("NFC"), after: word === "roman-after", set: index(set!), upto: Number(upto), beyond: index(beyond!) });
    }
    else if (word === "ahead") for (const x of rest) out.ahead.push([x, value]);
    else if (key === "digits") out.digits = value.split(/\s+/);
    else if (key === "solid") out.solid = true;
    else fail();
  }
  out.units.sort((a, b) => b[0].length - a[0].length);
  if (out.cardinal < 0) throw new PackError("the numbers section names no cardinal");
  return { ...out, ...more };
}
