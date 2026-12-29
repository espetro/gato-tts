<script lang="ts">
  import { onMount } from "svelte";
  import { fetchClipManifest, fetchConfig, fetchLanguages, fetchStats } from "./lib/api";
  import { createT, translations } from "./i18n";
  import type { AppData, DemoLanguage } from "./types";
  import FeedbackApp from "./components/FeedbackApp.svelte";
  import Landing from "./components/Landing.svelte";

  type Route =
    | { kind: "loading" }
    | { kind: "landing" }
    | { kind: "feedback"; lang: string }
    | { kind: "notfound" };

  let data = $state<AppData | null>(null);
  let route = $state<Route>({ kind: "loading" });
  let error = $state("");
  const tEn = createT("en");
  const feedbackLang = $derived(route.kind === "feedback" ? route.lang : "");

  onMount(async () => {
    try {
      const [config, clipManifest, languages, statsResponse] = await Promise.all([
        fetchConfig(),
        fetchClipManifest(),
        fetchLanguages(),
        fetchStats(),
      ]);
      const clipLanguages = new Set(
        clipManifest.languages.filter((group) => group.clips?.length).map((group) => group.lang)
      );
      const feedbackLanguages: DemoLanguage[] = languages.filter(
        (lang) => clipLanguages.has(lang.code) && translations[lang.code]
      );
      data = {
        config,
        clips: clipManifest,
        languages: feedbackLanguages,
        stats: statsResponse.counts ?? {},
      };

      const path = location.pathname.replace(/\/+$/, "") || "/";
      if (path === "/") {
        route = { kind: "landing" };
      } else {
        const code = path.slice(1);
        route = feedbackLanguages.some((lang) => lang.code === code)
          ? { kind: "feedback", lang: code }
          : { kind: "notfound" };
      }
    } catch (cause) {
      error = cause instanceof Error ? cause.message : String(cause);
      route = { kind: "notfound" };
    }
  });
</script>

{#if error}
  <main class="shell">
    <div class="card">
      <h1>{tEn("pageTitle")}</h1>
      <p class="notice error" role="alert">{tEn("loadError")} {error}</p>
    </div>
  </main>
{:else if !data || route.kind === "loading"}
  <main class="shell">
    <div class="card">
      <p class="hint">Loading…</p>
    </div>
  </main>
{:else if route.kind === "landing"}
  <Landing languages={data.languages} counts={data.stats} t={tEn} />
{:else if route.kind === "feedback"}
  <FeedbackApp
    lang={feedbackLang}
    languages={data.languages}
    clips={data.clips.languages.find((group) => group.lang === feedbackLang)?.clips ?? []}
    config={data.config}
  />
{:else}
  <main class="shell">
    <div class="card">
      <h1>Not found</h1>
      <p class="hint">This page does not exist.</p>
      <p><a href="/">Back to the feedback home</a></p>
    </div>
  </main>
{/if}
