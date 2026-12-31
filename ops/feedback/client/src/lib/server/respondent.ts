import { base } from "$app/paths";
import type { RequestEvent } from "@sveltejs/kit";

export const RESPONDENT_COOKIE = "respondent_id";
const COOKIE_MAX_AGE = 60 * 60 * 24 * 365;

export function respondentFrom(event: RequestEvent): string | null {
  const value = event.cookies.get(RESPONDENT_COOKIE);
  return value && /^[A-Za-z0-9-]{8,80}$/.test(value) ? value : null;
}

export function respondentId(event: RequestEvent): { id: string; isNew: boolean } {
  const existing = respondentFrom(event);
  return existing ? { id: existing, isNew: false } : { id: crypto.randomUUID(), isNew: true };
}

export function setRespondentCookie(event: RequestEvent, id: string): void {
  event.cookies.set(RESPONDENT_COOKIE, id, {
    path: base || "/",
    httpOnly: true,
    sameSite: "lax",
    secure: event.url.protocol === "https:",
    maxAge: COOKIE_MAX_AGE,
  });
}
