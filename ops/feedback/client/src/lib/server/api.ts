import type { RequestEvent } from "@sveltejs/kit";
import { json } from "@sveltejs/kit";
import { q } from "./db";
import { validateProgress } from "../../../../src/progress.mjs";
import { validateSubmission } from "../../../../src/validation.mjs";

export { json };

const TURNSTILE_SECRET = process.env.TURNSTILE_SECRET ?? "";
const TURNSTILE_BYPASS = process.env.TURNSTILE_BYPASS === "true";

export const securityHeaders = {
  "X-Content-Type-Options": "nosniff",
  "X-Frame-Options": "DENY",
  "Referrer-Policy": "no-referrer",
  "Permissions-Policy": "camera=(), microphone=(), geolocation=()",
};

export async function readJson(event: RequestEvent, maxBytes = 64 * 1024): Promise<unknown | null> {
  try {
    const text = await event.request.text();
    if (text.length > maxBytes * 4) return null;
    return text ? JSON.parse(text) : null;
  } catch {
    return null;
  }
}

export async function verifyTurnstile(event: RequestEvent, token: unknown): Promise<boolean> {
  if (!TURNSTILE_SECRET) {
    const host = event.url.hostname;
    const local =
      host === "127.0.0.1" ||
      host === "localhost" ||
      host === "[::1]" ||
      host.endsWith(".localhost") ||
      host.startsWith("100.") ||
      TURNSTILE_BYPASS;
    return local;
  }
  if (typeof token !== "string" || !token) return false;
  const ip = event.request.headers.get("x-forwarded-for")?.split(",")[0]?.trim() ?? "";
  try {
    const body = new URLSearchParams({
      secret: TURNSTILE_SECRET,
      response: token,
      remoteip: ip,
    });
    const response = await fetch("https://challenges.cloudflare.com/turnstile/v0/siteverify", {
      method: "POST",
      headers: { "Content-Type": "application/x-www-form-urlencoded" },
      body,
    });
    if (!response.ok) return false;
    const result = (await response.json()) as { success?: boolean };
    return result.success === true;
  } catch {
    return false;
  }
}

export { validateProgress, validateSubmission, q };

export function clipItem(sessionId: string, row: any, ordinal: number, now: number) {
  return [
    sessionId, now, "fixed_clip", ordinal, row.clipId, row.clipHash, row.voice,
    row.understood, JSON.stringify(row.issues), row.comment, row.playCount,
    row.completedPlayback ? 1 : 0, row.responseMs, null, null, "[]",
    null, row.model ? JSON.stringify(row.model) : null, null, null, null,
  ];
}

export function customItem(sessionId: string, row: any, now: number) {
  return [
    sessionId, now, "custom_text", 0, null, null, row.voice, row.understood,
    JSON.stringify(row.issues), row.comment, row.playCount,
    row.completedPlayback ? 1 : 0, row.responseMs, row.speed, row.textLength,
    JSON.stringify(row.categories), row.text, row.model ? JSON.stringify(row.model) : null,
    row.synthesisMs, row.attempted ? 1 : 0, row.succeeded ? 1 : 0,
  ];
}
