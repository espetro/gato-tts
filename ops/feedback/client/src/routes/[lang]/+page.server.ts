import { error, redirect } from "@sveltejs/kit";
import { base } from "$app/paths";
import type { PageServerLoad } from "./$types";
import { clipsFor, config, feedbackLanguages, langInfo } from "$lib/server/data";
import { UI_LOCALES } from "$lib/server/locale";

export const load: PageServerLoad = ({ params }) => {
  const info = langInfo(params.lang);
  if (!info || !feedbackLanguages.some((lang) => lang.code === params.lang)) {
    // UI-only locales (en, es) have no feedback flow; send them to the
    // localized landing instead of a dead end.
    if ((UI_LOCALES as readonly string[]).includes(params.lang)) {
      redirect(302, `${base}/?lang=${params.lang}`);
    }
    error(404, "Unknown language");
  }
  return {
    lang: params.lang,
    languages: feedbackLanguages,
    langInfo: info,
    clips: clipsFor(params.lang),
    config,
  };
};
