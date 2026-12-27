/// <reference lib="webworker" />
import * as ort from "onnxruntime-web/wasm";
import wasm from "onnxruntime-web/ort-wasm-simd-threaded.wasm?url";

export type ToWorker = { load: { model: ArrayBuffer; style: ArrayBuffer; vocab: Record<string, number> } } | { symbols: string; speed: number };
export type FromWorker = { ready: true } | { samples: Float32Array<ArrayBuffer> } | { error: string };

const WIDTH = 256, FRAME = 600;
const send = (m: FromWorker, move: Transferable[] = []) => postMessage(m, { transfer: move });
let session: ort.InferenceSession, style: Float32Array, vocab: Record<string, number>;

async function speak(symbols: string, speed: number): Promise<Float32Array<ArrayBuffer>> {
  const ids = [0, ...[...symbols].flatMap((c) => vocab[c] ?? []), 10, 0];
  const row = Math.min(ids.length, style.length / WIDTH - 1) * WIDTH;
  const result = await session.run({
    input_ids: new ort.Tensor("int64", BigInt64Array.from(ids, BigInt), [1, ids.length]),
    style: new ort.Tensor("float32", style.slice(row, row + WIDTH), [1, WIDTH]),
    speed: new ort.Tensor("float32", [speed], [1]),
  });
  const [sound, lengths] = session.outputNames.map((n) => result[n]!);
  const samples = Float32Array.from(sound!.data as Float32Array, (x) => Math.max(-1, Math.min(1, x)));
  const silence = Math.max(0, Number((lengths!.data as BigInt64Array | Float32Array).at(-1)) - 1) * FRAME;
  return samples.slice(0, samples.length - silence);
}

// The page sends the next message when it has the answer to the last one.
onmessage = async ({ data }: MessageEvent<ToWorker>) => {
  try {
    if ("load" in data) {
      ort.env.wasm.numThreads = 1; // threads need headers that not every host can send
      ort.env.wasm.wasmPaths = { wasm };
      ({ vocab } = data.load);
      style = new Float32Array(data.load.style);
      session = await ort.InferenceSession.create(data.load.model, { executionProviders: ["wasm"] });
      send({ ready: true });
    } else {
      const samples = await speak(data.symbols, data.speed);
      send({ samples }, [samples.buffer]);
    }
  } catch (e) {
    send({ error: e instanceof Error ? e.message : String(e) });
  }
};
