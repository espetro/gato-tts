// Copies rule sets of a CLDR file with everything they call:
//   node src/cldr.ts common/rbnf/es.xml %spellout-numbering-year %spellout-ordinal-masculine > packs/es/numbers.txt
import { readFileSync } from "node:fs";

const [file, ...wanted] = process.argv.slice(2);
const source = readFileSync(file!, "utf8").replaceAll("&lt;", "<").replaceAll("&gt;", ">").replaceAll("&amp;", "&");
const spellout = /<rulesetGrouping type="SpelloutRules">[\s\S]*?<!\[CDATA\[([\s\S]*?)\]\]>/.exec(source)![1]!;
const sets = new Map(spellout.split(/^(?=%)/m).filter((s) => s.trim()).map((s) => [/^%[%\w-]+/.exec(s)![0], s.trim()]));
const used = new Set<string>();
const add = (name: string): void => {
  const set = sets.get(name);
  if (set === undefined) throw new Error(`${file} has no rule set ${name}`);
  if (used.has(name)) return;
  used.add(name);
  for (const [other] of set.slice(name.length).matchAll(/%[%\w-]+/g)) add(other);
};
wanted.forEach(add);
console.log("// From CLDR, common/rbnf (Unicode License v3). Copied by src/cldr.ts.");
for (const [name, set] of sets) if (used.has(name)) console.log(set);
