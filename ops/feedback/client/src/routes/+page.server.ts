import type { PageServerLoad } from "./$types";
import { config, feedbackLanguages } from "$lib/server/data";
import { statsCounts } from "$lib/server/db";

const FEEDBACK_CODES = new Set(feedbackLanguages.map((lang) => lang.code));

function preferredFeedbackLang(event: Parameters<PageServerLoad>[0]): string | undefined {
  const candidates: string[] = [];
  const param = event.url.searchParams.get("lang");
  const cookie = event.cookies.get("ui_lang");
  if (param) candidates.push(param);
  if (cookie) candidates.push(cookie);
  const header = event.request.headers.get("accept-language") ?? "";
  for (const part of header.split(",")) {
    const base = part.trim().split(";")[0]?.split("-")[0]?.toLowerCase() ?? "";
    if (base) candidates.push(base);
  }
  // UI locales without a feedback model (en, es) still suggest a related
  // feedback language is not possible; fall back to the first candidate that
  // is a real feedback target.
  for (const code of candidates) {
    if (FEEDBACK_CODES.has(code)) return code;
  }
  return undefined;
}

export const load: PageServerLoad = (event) => ({
  languages: feedbackLanguages,
  counts: statsCounts(),
  suggested: preferredFeedbackLang(event),
  config,
});
