// Proxy to the local Python TTS service (server/tts.py). The service keeps
// per-language ONNX sessions warm and evicts them after an idle TTL.

const TTS_URL = process.env.TTS_URL ?? "http://127.0.0.1:3011";

export interface TtsResponse {
  audio: ArrayBuffer;
  seconds: number | null;
  synthesisMs: number | null;
  ipa: string | null;
  warning: string | null;
}

export async function synthesize(input: {
  code: string;
  voice: string;
  text: string;
  speed: number;
}): Promise<TtsResponse> {
  const response = await fetch(`${TTS_URL}/synthesize`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(input),
  });
  if (!response.ok) {
    const detail = await response.text().catch(() => "");
    throw new Error(`tts ${response.status}: ${detail.slice(0, 200)}`);
  }
  const audio = await response.arrayBuffer();
  const num = (name: string) => {
    const raw = response.headers.get(name);
    const value = raw == null ? NaN : Number(raw);
    return Number.isFinite(value) ? value : null;
  };
  return {
    audio,
    seconds: num("x-tts-seconds"),
    synthesisMs: num("x-tts-ms"),
    ipa: response.headers.get("x-tts-ipa"),
    warning: response.headers.get("x-tts-warning"),
  };
}
