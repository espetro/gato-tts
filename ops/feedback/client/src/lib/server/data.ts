// Static app data shared by SSR loads and API routes: the clip manifest, the
// per-language TTS metadata and the feedback config. JSON imports keep a
// single source of truth with the files served from /static.

import { base } from "$app/paths";
import clipManifest from "../../../static/clips/manifest.json";
import languagesJson from "../../../../server/languages.json";
import { translations } from "../i18n";
import type { Clip, ClipManifest, DemoLanguage, FeedbackConfig } from "../types";

export const FLOW_VERSION = "2026-12-29-feedback-v2";

export const manifest = clipManifest as ClipManifest;
export const languages = languagesJson as DemoLanguage[];

export const config: FeedbackConfig = { flowVersion: FLOW_VERSION };

const clipLangs = new Set(
  manifest.languages.filter((group) => group.clips?.length).map((group) => group.lang)
);

// Feedback targets need prepared clips, a TTS model and UI strings.
export const feedbackLanguages: DemoLanguage[] = languages.filter(
  (lang) => clipLangs.has(lang.code) && translations[lang.code] != null
);

export function clipsFor(lang: string): Clip[] {
  const clips = manifest.languages.find((group) => group.lang === lang)?.clips ?? [];
  return clips.map((clip) => ({
    ...clip,
    file: `${base}/${clip.file.replace(/^\//, "")}`,
  }));
}

export function langInfo(code: string): DemoLanguage | undefined {
  return languages.find((lang) => lang.code === code);
}
