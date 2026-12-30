<script lang="ts">
  import "@fontsource-variable/host-grotesk";
  import "../app.css";
  import { onMount } from "svelte";
  import { page } from "$app/state";
  import { createT } from "$lib/i18n";

  let { data, children } = $props();
  const t = $derived(createT(data.locale));

  onMount(() => {
    document.documentElement.lang = data.locale;
  });

  function switchLocale(event: Event) {
    const locale = (event.currentTarget as HTMLSelectElement).value;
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
    <div class="shell header-inner">
      <a class="brand" href="/">
        <span class="brand-mark" aria-hidden="true"><i></i><i></i><i></i><i></i><i></i><i></i><i></i></span>
        <span class="brand-text">Gato TTS <em>research</em></span>
      </a>
      <label class="locale-picker">
        <span class="sr-only">{t("languageLabel")}</span>
        <select aria-label={t("languageLabel")} value={data.locale} onchange={switchLocale}>
          {#each data.locales as locale (locale.code)}
            <option value={locale.code}>{locale.name}</option>
          {/each}
        </select>
      </label>
    </div>
  </header>
  {@render children()}
</div>

<style>
  .page {
    min-height: 100%;
  }
  .site-header {
    border-bottom: 1px solid var(--border);
    background: var(--surface);
  }
  .header-inner {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 16px;
    padding-top: 14px;
    padding-bottom: 14px;
  }
  .brand {
    display: inline-flex;
    align-items: center;
    gap: 10px;
    color: var(--ink);
    text-decoration: none;
  }
  .brand-text {
    font-family: var(--font-display);
    font-size: var(--text-lead);
    font-weight: 700;
    letter-spacing: -0.02em;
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
  .locale-picker select {
    width: auto;
    padding: 7px 10px;
    font-size: var(--text-meta);
    font-weight: 600;
    border-color: var(--border-strong);
    background: #fff;
    cursor: pointer;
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
