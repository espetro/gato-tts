import type { DemoLanguage } from "../types";

export interface SpeechProgress {
  code: string;
  percent: number;
}

export interface SpeechReady {
  code: string;
}

export interface SpeechResult {
  id: number;
  samples: Int16Array | ArrayLike<number>;
  rate: number;
  took: number;
  error?: string;
}

export interface SpeechFailure {
  code?: string;
  message: string;
}

function wav(samples: Int16Array | ArrayLike<number>, rate: number): Blob {
  const pcm =
    samples instanceof Int16Array
      ? samples
      : Int16Array.from(samples as ArrayLike<number>);
  const buffer = new ArrayBuffer(44 + pcm.byteLength);
  const view = new DataView(buffer);
  const bytes = new Uint8Array(buffer);
  const tag = (at: number, text: string) => {
    for (let i = 0; i < text.length; i += 1) view.setUint8(at + i, text.charCodeAt(i));
  };
  tag(0, "RIFF");
  view.setUint32(4, 36 + pcm.byteLength, true);
  tag(8, "WAVE");
  tag(12, "fmt ");
  view.setUint32(16, 16, true);
  view.setUint16(20, 1, true);
  view.setUint16(22, 1, true);
  view.setUint32(24, rate, true);
  view.setUint32(28, rate * 2, true);
  view.setUint16(32, 2, true);
  view.setUint16(34, 16, true);
  tag(36, "data");
  view.setUint32(40, pcm.byteLength, true);
  bytes.set(new Uint8Array(pcm.buffer, pcm.byteOffset, pcm.byteLength), 44);
  return new Blob([buffer], { type: "audio/wav" });
}

export class SpeechEngine {
  onprogress: ((event: SpeechProgress) => void) | null = null;
  onready: ((event: SpeechReady) => void) | null = null;
  onresult: ((event: SpeechResult) => void) | null = null;
  onfailed: ((event: SpeechFailure) => void) | null = null;

  private worker: Worker | null = null;
  private ready = new Set<string>();
  private request = 0;

  isReady(code: string): boolean {
    return this.ready.has(code);
  }

  private ensureWorker(): Worker {
    if (this.worker) return this.worker;
    const worker = new Worker("/vendor/worker.js", { type: "module" });
    worker.onmessage = ({ data }) => {
      if (data?.type === "progress") this.onprogress?.(data as SpeechProgress);
      else if (data?.type === "ready") {
        this.ready.add(data.code);
        this.onready?.(data as SpeechReady);
      } else if (data?.type === "failed") this.onfailed?.(data as SpeechFailure);
      else if (data?.type === "result") this.onresult?.(data as SpeechResult);
    };
    worker.onerror = (event) => this.onfailed?.({ message: event.message || "worker error" });
    this.worker = worker;
    return worker;
  }

  // Svelte $state proxies cannot cross the worker boundary; languages.json is
  // plain JSON, so a structured round-trip restores a cloneable object.
  private plainLang(lang: DemoLanguage): DemoLanguage {
    return JSON.parse(JSON.stringify(lang)) as DemoLanguage;
  }

  load(lang: DemoLanguage): void {
    const worker = this.ensureWorker();
    if (!this.ready.has(lang.code)) worker.postMessage({ type: "load", lang: this.plainLang(lang) });
  }

  speak(input: { lang: DemoLanguage; text: string; voice: string; speed: number }): number {
    const worker = this.ensureWorker();
    this.request += 1;
    worker.postMessage({
      type: "speak",
      id: this.request,
      lang: this.plainLang(input.lang),
      text: input.text,
      voice: input.voice,
      speed: input.speed,
    });
    return this.request;
  }

  wavUrl(samples: Int16Array | ArrayLike<number>, rate: number): string {
    return URL.createObjectURL(wav(samples, rate));
  }

  terminate(): void {
    this.worker?.terminate();
    this.worker = null;
    this.ready.clear();
  }
}
