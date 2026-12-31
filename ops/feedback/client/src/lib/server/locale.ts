// UI locale detection: explicit ?lang= choice, then the ui_lang cookie, then
// Accept-Language. The feedback language lives in the URL path and is
// independent of the UI locale.

import { base } from "$app/paths";
import type { RequestEvent } from "@sveltejs/kit";

export const UI_LOCALES = ["en", "es", "ca", "gl", "pl", "eu", "nl"] as const;
export type UiLocale = (typeof UI_LOCALES)[number];

export const LOCALE_NAMES: Record<string, string> = {
  en: "English",
  es: "Español",
  ca: "Català",
  gl: "Galego",
  pl: "Polski",
  eu: "Euskara",
  nl: "Nederlands",
};

const COOKIE = "ui_lang";

function isUiLocale(value: string | null | undefined): value is UiLocale {
  return !!value && (UI_LOCALES as readonly string[]).includes(value);
}

function fromAcceptLanguage(header: string | null): UiLocale | null {
  if (!header) return null;
  for (const part of header.split(",")) {
    const tag = part.trim().split(";")[0]?.toLowerCase() ?? "";
    const base = tag.split("-")[0] ?? "";
    if (isUiLocale(base)) return base;
  }
  return null;
}

export function detectLocale(event: RequestEvent): UiLocale {
  const param = event.url.searchParams.get("lang");
  if (isUiLocale(param)) return param;
  const cookie = event.cookies.get(COOKIE);
  if (isUiLocale(cookie)) return cookie;
  return fromAcceptLanguage(event.request.headers.get("accept-language")) ?? "en";
}

export function persistLocale(event: RequestEvent, locale: UiLocale): void {
  if (event.cookies.get(COOKIE) !== locale) {
    event.cookies.set(COOKIE, locale, {
      path: base || "/",
      sameSite: "lax",
      maxAge: 60 * 60 * 24 * 365,
      secure: event.url.protocol === "https:",
    });
  }
}
