import type { ProgressDraft } from "../types";

async function getJson<T>(url: string): Promise<T> {
  const response = await fetch(url, { cache: "no-store", credentials: "same-origin" });
  if (!response.ok) throw new Error(`${response.status} ${url}`);
  return (await response.json()) as T;
}

export function fetchConfig() {
  return getJson<{ flowVersion: string; turnstileSiteKey?: string }>("/feedback-config.json");
}

export function fetchClipManifest() {
  return getJson<{ languages: { lang: string; clips: import("../types").Clip[] }[] }>("/clips/manifest.json");
}

export function fetchLanguages() {
  return getJson<import("../types").DemoLanguage[]>("/vendor/languages.json");
}

export function fetchStats() {
  return getJson<{ ok: boolean; counts: Record<string, number> }>("/api/stats");
}

export function fetchProgress(lang: string) {
  return getJson<{
    ok: boolean;
    completed?: boolean;
    draft: (ProgressDraft & { step?: string; clipIndex?: number }) | null;
  }>(`/api/progress?lang=${encodeURIComponent(lang)}`);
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
  await fetch("/api/progress", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
    credentials: "same-origin",
    keepalive,
  });
}

export async function submitFeedback(payload: Record<string, unknown>): Promise<{ ok: boolean; duplicate?: boolean }> {
  const response = await fetch("/api/feedback", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
    credentials: "same-origin",
  });
  const result = (await response.json().catch(() => ({}))) as { ok?: boolean; duplicate?: boolean; error?: string };
  if (!response.ok || !result.ok) throw new Error(result.error ?? `HTTP ${response.status}`);
  return { ok: true, duplicate: result.duplicate === true };
}
