// The binding of browsers and Node, src/g2p.ts. py/gato_build.py writes the packs; the other tests are in Python.
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { test } from "node:test";
import { G2P } from "../src/g2p.ts";

const dist = (name: string): Uint8Array => readFileSync(new URL(`../dist/${name}`, import.meta.url));

test("a pack loads and reads words and numbers", async () => {
  const g = await G2P.load(dist("g2p.wasm"), dist("es.pack"));
  assert.equal(g.ipa("son las 3"), g.ipa("son las tres"));
  assert.notEqual(g.ipa("son las 3"), g.ipa("son las"));
});

test("a broken pack is refused with a reason", async () => {
  await assert.rejects(G2P.load(dist("g2p.wasm"), new Uint8Array([9, 0, 0, 0])), /pack refused: pack too short/);
});
