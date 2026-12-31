import { redirect, type Handle } from "@sveltejs/kit";
import { base } from "$app/paths";

const LEGACY_ROOT_LANGS = new Set(["ca", "gl", "pl", "eu", "nl", "en", "es"]);

export const handle: Handle = async ({ event, resolve }) => {
  const path = event.url.pathname;
  if (path === "/" || path === "") {
    redirect(302, `${base}/`);
  }
  const first = path.split("/").filter(Boolean)[0];
  if (first && LEGACY_ROOT_LANGS.has(first) && !path.startsWith(base)) {
    redirect(302, `${base}${path}${event.url.search}`);
  }
  return resolve(event);
};
