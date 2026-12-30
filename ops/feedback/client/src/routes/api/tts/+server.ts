import { json } from "@sveltejs/kit";
import type { RequestHandler } from "./$types";
import { langInfo } from "$lib/server/data";
import { synthesize } from "$lib/server/tts";

const MAX_CHARS = 500;

export const POST: RequestHandler = async (event) => {
  let body: any;
  try {
    body = await event.request.json();
  } catch {
    return json({ ok: false, error: "invalid_json" }, { status: 400 });
  }
  const code = String(body?.code ?? "");
  const voice = String(body?.voice ?? "");
  const text = String(body?.text ?? "").trim();
  const speed = Number(body?.speed ?? 1);
  if (!langInfo(code)) return json({ ok: false, error: "unknown_language" }, { status: 400 });
  if (!["female", "male"].includes(voice)) return json({ ok: false, error: "bad_voice" }, { status: 400 });
  if (!text || text.length > MAX_CHARS) return json({ ok: false, error: "bad_text" }, { status: 400 });
  if (!Number.isFinite(speed) || speed < 0.5 || speed > 2) {
    return json({ ok: false, error: "bad_speed" }, { status: 400 });
  }
  try {
    const result = await synthesize({ code, voice, text, speed });
    // Only ASCII-safe numeric headers are forwarded; ipa/warning stay server-side.
    return new Response(result.audio, {
      headers: {
        "Content-Type": "audio/wav",
        "Cache-Control": "no-store",
        ...(result.seconds != null ? { "X-Tts-Seconds": String(result.seconds) } : {}),
        ...(result.synthesisMs != null ? { "X-Tts-Ms": String(result.synthesisMs) } : {}),
      },
    });
  } catch (err) {
    console.error("tts failed", err);
    return json({ ok: false, error: "synthesis_failed" }, { status: 502 });
  }
};
