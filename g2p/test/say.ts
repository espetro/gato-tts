// Reads lines from the standard input and prints their phones as they come: node test/say.ts <language>
import { readFileSync } from "node:fs";
import { createInterface } from "node:readline";
import { build } from "../src/build.ts";
import { G2P } from "../src/g2p.ts";

const g2p = await G2P.load(readFileSync(new URL("../dist/g2p.wasm", import.meta.url)), build(process.argv[2]!));
for await (const line of createInterface({ input: process.stdin })) console.log(g2p.ipa(line));
