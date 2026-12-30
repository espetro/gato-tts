import { json, readJson } from "$lib/server/api";
import { q } from "$lib/server/db";
import { feedbackLanguages } from "$lib/server/data";
import { UI_LOCALES } from "$lib/server/locale";
import type { RequestHandler } from "./$types";

const EMAIL_RE = /^[^\s@]+@[^\s@]+\.[^\s@]+$/;
const FEEDBACK_CODES = new Set(feedbackLanguages.map((lang) => lang.code));
const UI_CODES: ReadonlySet<string> = new Set(UI_LOCALES);

export const POST: RequestHandler = async (event) => {
  const input = await readJson(event, 8 * 1024);
  if (input === null || typeof input !== "object") {
    return json({ ok: false, error: "invalid_json" }, { status: 400 });
  }
  const body = input as Record<string, unknown>;
  const email = typeof body.email === "string" ? body.email.trim().toLowerCase().slice(0, 254) : "";
  if (!EMAIL_RE.test(email)) {
    return json({ ok: false, error: "invalid_email" }, { status: 400 });
  }
  const lang = typeof body.lang === "string" && FEEDBACK_CODES.has(body.lang) ? body.lang : null;
  const uiLang = typeof body.uiLang === "string" && UI_CODES.has(body.uiLang) ? body.uiLang : null;
  q.notifyInsert.run(email, lang, uiLang, Date.now());
  return json({ ok: true });
};
