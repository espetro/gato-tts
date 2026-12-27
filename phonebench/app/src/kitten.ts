import type { SayOptions, Voice } from "phonebench-core";
import { toVoice } from "./notation.ts";
import type { FromWorker, ToWorker } from "./worker.ts";

const RATE = 24000, KEEP = 60;
type Sound = Float32Array<ArrayBuffer>;
type Job = { symbols: string; speed: number; done: (s: Sound) => void; fail: (e: Error) => void };

export type KittenFiles = { model: Promise<ArrayBuffer>; style: Promise<ArrayBuffer>; vocab: Promise<Record<string, number>> };

/** A Kitten TTS 2 voice, or one of ours with the same shape, in a worker. */
export class KittenVoice implements Voice {
  readonly ready: Promise<void>;
  readonly #language: string;
  readonly #worker = new Worker(new URL("./worker.ts", import.meta.url), { type: "module" });
  /** What is still to be made. The newest goes first: it is what the speaker waits for. */
  readonly #jobs: Job[] = [];
  #now: Job | undefined;
  readonly #made = new Map<string, Promise<Sound>>();
  #audio: AudioContext | undefined;
  #playing: AudioBufferSourceNode | undefined;
  #turn = 0;

  constructor(language: string, files: KittenFiles) {
    this.#language = language;
    this.ready = new Promise((done, fail) => {
      const failAll = (e: Error) => { fail(e); for (const j of [this.#now, ...this.#jobs.splice(0)]) j?.fail(e); this.#now = undefined; };
      this.#worker.onerror = (e) => failAll(new Error(e.message || "The voice stopped."));
      this.#worker.onmessage = ({ data }: MessageEvent<FromWorker>) => {
        if ("ready" in data) return done();
        if (!this.#now) return failAll(new Error("error" in data ? data.error : "The voice answered out of turn."));
        if ("samples" in data) this.#now.done(data.samples);
        else this.#now.fail(new Error(data.error));
        this.#now = undefined;
        this.#work();
      };
      Promise.all([files.model, files.style, files.vocab]).then(([model, style, vocab]) => this.#send({ load: { model, style, vocab } }, [model, style]), fail);
    });
    this.ready.catch(() => {}); // whoever says something hears of it
  }

  async say(ipa: string, { speed = 1 }: SayOptions = {}): Promise<void> {
    this.stop();
    const turn = this.#turn;
    // Browsers allow sound only after a tap, so this comes before anything that takes time.
    const audio = (this.#audio ??= new AudioContext());
    if (audio.state === "suspended") void audio.resume();
    const samples = await this.#make(ipa, speed);
    if (turn !== this.#turn || !samples.length) return;
    const buffer = audio.createBuffer(1, samples.length, RATE);
    buffer.copyToChannel(samples, 0);
    const source = (this.#playing = audio.createBufferSource());
    source.buffer = buffer;
    source.connect(audio.destination);
    source.start();
  }

  prepare(ipa: string, { speed = 1 }: SayOptions = {}): void {
    this.#make(ipa, speed).catch(() => {});
  }

  stop(): void {
    this.#turn++;
    this.#playing?.stop();
    this.#playing = undefined;
  }

  close(): void {
    this.stop();
    this.#worker.terminate();
    void this.#audio?.close();
  }

  #make(ipa: string, speed: number): Promise<Sound> {
    const symbols = toVoice(this.#language, ipa), key = `${speed} ${symbols}`;
    const k = this.#jobs.findIndex((j) => j.symbols === symbols && j.speed === speed);
    if (k >= 0) this.#jobs.push(...this.#jobs.splice(k, 1));
    let sound = this.#made.get(key);
    if (!sound) {
      sound = this.ready.then(() => new Promise<Sound>((done, fail) => {
        this.#jobs.push({ symbols, speed, done, fail });
        this.#work();
      }));
      sound.catch(() => this.#made.delete(key));
      this.#made.set(key, sound);
      if (this.#made.size > KEEP) this.#made.delete(this.#made.keys().next().value!);
    }
    return sound;
  }

  #work(): void {
    if (this.#now || !this.#jobs.length) return;
    this.#now = this.#jobs.pop()!;
    this.#send({ symbols: this.#now.symbols, speed: this.#now.speed });
  }

  #send(m: ToWorker, move: Transferable[] = []): void { this.#worker.postMessage(m, move); }
}
