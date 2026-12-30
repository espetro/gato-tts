<script lang="ts">
  import { LANGUAGE_NAMES } from "../i18n";

  interface LanguageOption {
    code: string;
    name: string;
  }

  interface Props {
    languages: LanguageOption[];
    counts: Record<string, number>;
    suggested?: string;
    t: (key: string, params?: Record<string, string | number>) => string;
  }

  let { languages, counts, suggested, t }: Props = $props();

  const options = $derived(
    languages.map((lang) => ({
      code: lang.code,
      name: LANGUAGE_NAMES[lang.code] ?? lang.name,
    }))
  );

  const total = $derived(Object.values(counts).reduce((sum, n) => sum + n, 0));
  let selected = $state("");
  $effect(() => {
    if (!selected) {
      selected = options.some((lang) => lang.code === suggested) ? suggested! : (options[0]?.code ?? "ca");
    }
  });

  function start() {
    location.href = `/${selected}`;
  }
</script>

<main class="shell landing">
  <section class="card intro-card">
    <p class="eyebrow">{t("landingKicker")}</p>
    <h1>{t("pageTitle")}</h1>
    <p class="lead">{t("landingAbstract")}</p>

    <div class="landing-facts">
      <span class="fact fact-time">
        <strong>{t("landingTimeBadge")}</strong>
        <span>{t("landingTimeHint")}</span>
      </span>
      <span class="fact">
        <strong>{total}</strong>
        <span>{t("landingTotalResponses")}</span>
      </span>
    </div>

    <div class="landing-grid">
      <div>
        <h3>{t("landingWhatTitle")}</h3>
        <p class="hint">{t("landingWhatBody")}</p>
      </div>
      <div>
        <h3>{t("landingPrivacyTitle")}</h3>
        <p class="hint">{t("landingPrivacyBody")}</p>
      </div>
    </div>

    <form
      onsubmit={(event) => {
        event.preventDefault();
        start();
      }}
    >
      <label class="field-label" for="landing-language">{t("landingLanguageLabel")}</label>
      <select id="landing-language" bind:value={selected}>
        {#each options as lang (lang.code)}
          <option value={lang.code}>{lang.name}</option>
        {/each}
      </select>

      <div class="landing-stats" aria-label={t("landingCountsNote")}>
        {#each options as lang (lang.code)}
          <span class="stat">
            <strong>{lang.name}</strong>
            {" · "}
            {counts[lang.code] ?? 0}
          </span>
        {/each}
      </div>
      <p class="fineprint">{t("landingCountsNote")}</p>

      <div class="actions">
        <button class="primary" type="submit">{t("landingStart")}</button>
      </div>
    </form>
  </section>
</main>

<style>
  .landing {
    padding-top: 40px;
  }
  .lead {
    font-size: var(--text-lead);
    color: var(--soft);
  }
  .landing-facts {
    display: flex;
    flex-wrap: wrap;
    gap: 10px;
    margin: 18px 0 4px;
  }
  .fact {
    display: inline-flex;
    flex-direction: column;
    gap: 2px;
    padding: 10px 14px;
    border: 1px solid var(--border);
    border-radius: var(--radius-md);
    background: var(--elevated);
  }
  .fact strong {
    font-family: var(--font-display);
    font-size: var(--text-lead);
    line-height: 1.1;
  }
  .fact span {
    color: var(--muted-strong);
    font-size: var(--text-meta);
  }
  .fact-time {
    border-color: var(--accent);
    background: var(--accent-soft);
  }
  .landing-grid {
    display: grid;
    gap: 16px;
    margin: 22px 0;
  }
  .landing-stats {
    display: flex;
    flex-wrap: wrap;
    gap: 8px;
    margin: 14px 0 6px;
  }
  .actions {
    justify-content: flex-start;
  }
</style>
