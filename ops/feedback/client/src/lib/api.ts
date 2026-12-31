import { base } from "$app/paths";
import type { ProgressDraft } from "./types";

function apiUrl(path: string): string {
  return `${base}${path}`;
}

async function getJson<T>(url: string): Promise<T> {
  const response = await fetch(url, { cache: "no-store", credentials: "same-origin" });
  if (!response.ok) throw new Error(`${response.status} ${url}`);
  return (await response.json()) as T;
}

export function fetchProgress(lang: string) {
  return getJson<{
    ok: boolean;
    completed?: boolean;
    draft: (ProgressDraft & { step?: string; clipIndex?: number }) | null;
  }>(apiUrl(`/api/progress?lang=${encodeURIComponent(lang)}`));
}

export interface ProgressPayload {
  lang: string;
  sessionId: string;
  step: string;
  clipIndex: number;
  state: unknown;
  events?: unknown[];
}

export async function saveProgress(payload: ProgressPayload, keepalive = false): Promise<void> {
  await fetch(apiUrl("/api/progress"), {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
    credentials: "same-origin",
    keepalive,
  });
}

export async function submitFeedback(payload: Record<string, unknown>): Promise<{ ok: boolean; duplicate?: boolean }> {
  const response = await fetch(apiUrl("/api/feedback"), {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
    credentials: "same-origin",
  });
  const result = (await response.json().catch(() => ({}))) as { ok?: boolean; duplicate?: boolean; error?: string };
  if (!response.ok || !result.ok) throw new Error(result.error ?? `HTTP ${response.status}`);
  return { ok: true, duplicate: result.duplicate === true };
}

export async function notifySignup(input: {
  email: string;
  lang: string;
  uiLang: string;
}): Promise<void> {
  const response = await fetch(apiUrl("/api/notify"), {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(input),
    credentials: "same-origin",
    keepalive: true,
  });
  if (!response.ok) throw new Error(`notify ${response.status}`);
}

export interface SynthResult {
  audio: Blob;
  seconds: number | null;
}

export async function synthesizeSpeech(input: {
  code: string;
  voice: string;
  text: string;
  speed: number;
}): Promise<SynthResult> {
  const response = await fetch(apiUrl("/api/tts"), {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(input),
    credentials: "same-origin",
  });
  if (!response.ok) throw new Error(`tts ${response.status}`);
  const secondsHeader = response.headers.get("x-tts-seconds");
  const seconds = secondsHeader == null ? null : Number(secondsHeader);
  return {
    audio: await response.blob(),
    seconds: Number.isFinite(seconds) ? seconds : null,
  };
}
