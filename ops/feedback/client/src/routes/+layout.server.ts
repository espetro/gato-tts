import type { LayoutServerLoad } from "./$types";
import { detectLocale, LOCALE_NAMES, persistLocale, UI_LOCALES } from "$lib/server/locale";

export const load: LayoutServerLoad = (event) => {
  const locale = detectLocale(event);
  persistLocale(event, locale);
  return { locale, locales: UI_LOCALES.map((code) => ({ code, name: LOCALE_NAMES[code] })) };
};
