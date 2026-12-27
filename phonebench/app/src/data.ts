import type { Sentence } from "phonebench-core";
import { G2P } from "../../../g2p/src/g2p.ts";
import { KittenVoice } from "./kitten.ts";

export type Language = { id: string; name: string; dialect: string; pack: string; voice: string; again: boolean };
export type Index = { languages: Language[]; hints: Record<string, string> };
export type Loaded = { sentences: Sentence[]; before: Record<string, string> | null; g2p: G2P; voice: KittenVoice };

const get = async (name: string): Promise<Response> => {
  const r = await fetch(`${import.meta.env.BASE_URL}data/${name}`);
  if (!r.ok) throw new Error(`Could not load ${name} (${r.status}).`);
  return r;
};
const bytes = async (name: string) => (await get(name)).arrayBuffer();

/** Voices are large, so they stay in the browser. The version in the name keeps an old one from being used. */
async function keptBytes(name: string, version: string): Promise<ArrayBuffer> {
  if (!("caches" in globalThis)) return bytes(name);
  const cache = await caches.open("phonebench-voices"), key = `/${version}/${name}`;
  const kept = await cache.match(key);
  if (kept) return kept.arrayBuffer();
  const r = await get(name);
  await cache.put(key, r.clone()).catch(() => {}); // no room is no reason to stop
  return r.arrayBuffer();
}

export const loadIndex = async (): Promise<Index> => (await get("index.json")).json();

export async function loadLanguage({ id, voice }: Language): Promise<Loaded> {
  const speaker = new KittenVoice(id, { model: keptBytes(`${id}.onnx`, voice), style: bytes(`${id}.style.bin`), vocab: get("vocab.json").then((r) => r.json()) });
  const [text, wasm, pack] = await Promise.all([get(`${id}.json`).then((r) => r.json()), bytes("g2p.wasm"), bytes(`${id}.pack`)]);
  return { ...text, g2p: await G2P.load(wasm, new Uint8Array(pack)), voice: speaker };
}
