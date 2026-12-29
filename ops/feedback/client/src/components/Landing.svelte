<script lang="ts">
  import { LANGUAGE_NAMES } from "../i18n";

  interface LanguageOption {
    code: string;
    name: string;
  }

  interface Props {
    languages: LanguageOption[];
    counts: Record<string, number>;
    t: (key: string, params?: Record<string, string | number>) => string;
  }

  let { languages, counts, t }: Props = $props();
  let selected = $state(languages[0]?.code ?? "ca");

  const options = $derived(
    languages.map((lang) => ({
      code: lang.code,
      name: LANGUAGE_NAMES[lang.code] ?? lang.name,
    }))
  );

  function start() {
    location.href = `/${selected}`;
  }
</script>

<main class="shell landing">
  <section class="card intro-card">
    <div class="wave-mark" aria-hidden="true"><i></i><i></i><i></i><i></i><i></i><i></i><i></i></div>
    <p class="eyebrow">{t("landingKicker")}</p>
    <h1>{t("pageTitle")}</h1>
    <p class="lead">{t("landingAbstract")}</p>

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
