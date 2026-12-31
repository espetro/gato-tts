<script lang="ts">
  import "@fontsource-variable/host-grotesk";
  import "../app.css";
  import { onMount } from "svelte";
  import { base } from "$app/paths";
  import { page } from "$app/state";
  import { createT } from "$lib/i18n";
  import Select from "$lib/ui/select.svelte";
  import type { Snippet } from "svelte";

  let {
    data,
    children,
  }: {
    data: { locale: string; locales: { code: string; name: string }[] };
    children: Snippet;
  } = $props();
  const t = $derived(createT(data.locale));

  onMount(() => {
    document.documentElement.lang = data.locale;
  });

  function switchLocale(locale: string) {
    const url = new URL(page.url);
    url.searchParams.set("lang", locale);
    location.href = url.toString();
  }
</script>

<svelte:head>
  <title>{t("pageTitle")} — Gato TTS research</title>
  <meta name="description" content={t("landingAbstract")} />
</svelte:head>

<div class="page">
  <header class="site-header">
    <div class="header-inner">
      <a class="brand" href={`${base}/`}>
        <span class="brand-mark" aria-hidden="true"><i></i><i></i><i></i><i></i><i></i><i></i><i></i></span>
        <span class="brand-text">Gato TTS <em>research</em></span>
      </a>
      <label class="locale-picker">
        <span class="sr-only">{t("languageLabel")}</span>
        <Select
          items={data.locales.map((locale) => ({ value: locale.code, label: locale.name }))}
          value={data.locale}
          ariaLabel={t("languageLabel")}
          class="w-28 rounded-lg"
          compact
          onValueChange={switchLocale}
        />
      </label>
    </div>
  </header>
  {@render children()}
</div>

<style>
  .page {
    min-height: 100dvh;
  }
  .site-header {
    padding-top: 20px;
  }
  .header-inner {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 16px;
    width: min(680px, calc(100% - 40px));
    margin: 0 auto;
    padding: 8px 10px 8px 16px;
    border-radius: var(--radius-lg);
    background: var(--surface);
    box-shadow: 0 0 0 1px rgba(26, 26, 26, 0.06), 0 10px 30px rgba(26, 26, 26, 0.04);
  }
  .brand {
    display: inline-flex;
    align-items: center;
    gap: 10px;
    color: var(--ink);
    text-decoration: none;
  }
  .locale-picker {
    width: 8.75rem;
    flex: 0 0 auto;
  }
  .brand-text {
    font-family: var(--font-display);
    font-size: 1.05rem;
    font-weight: 650;
    letter-spacing: -0.03em;
    white-space: nowrap;
  }
  .brand-text em {
    color: var(--accent-dark);
    font-style: normal;
    font-weight: 500;
  }
  .brand-mark {
    display: inline-flex;
    align-items: flex-end;
    gap: 3px;
    height: 22px;
  }
  .brand-mark i {
    display: block;
    width: 4px;
    border-radius: var(--radius-pill);
    background: var(--accent);
  }
  .brand-mark i:nth-child(1) { height: 8px; opacity: 0.45; }
  .brand-mark i:nth-child(2) { height: 13px; opacity: 0.6; }
  .brand-mark i:nth-child(3) { height: 17px; }
  .brand-mark i:nth-child(4) { height: 11px; opacity: 0.65; }
  .brand-mark i:nth-child(5) { height: 15px; opacity: 0.8; }
  .brand-mark i:nth-child(6) { height: 9px; opacity: 0.5; }
  .brand-mark i:nth-child(7) { height: 13px; opacity: 0.7; }
  @media (max-width: 620px) {
    .header-inner {
      width: min(100% - 24px, 680px);
      padding: 6px 8px 6px 12px;
    }
    .brand-text {
      font-size: 0.95rem;
    }
    .locale-picker {
      width: 7.75rem;
    }
  }
  .sr-only {
    position: absolute;
    width: 1px;
    height: 1px;
    padding: 0;
    margin: -1px;
    overflow: hidden;
    clip: rect(0 0 0 0);
    white-space: nowrap;
    border: 0;
  }
</style>
