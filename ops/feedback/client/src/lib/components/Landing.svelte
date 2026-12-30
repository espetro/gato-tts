<script lang="ts">
  import { notifySignup } from "../api";
  import { LANGUAGE_NAMES } from "../i18n";

  interface LanguageOption {
    code: string;
    name: string;
  }

  interface Props {
    languages: LanguageOption[];
    suggested?: string;
    uiLang: string;
    t: (key: string, params?: Record<string, string | number>) => string;
  }

  let { languages, suggested, uiLang, t }: Props = $props();

  const options = $derived(
    languages.map((lang) => ({
      code: lang.code,
      name: LANGUAGE_NAMES[lang.code] ?? lang.name,
    }))
  );

  let selected = $state("");
  let email = $state("");
  let emailError = $state("");
  let submitting = $state(false);
  $effect(() => {
    if (!selected) {
      selected = options.some((lang) => lang.code === suggested) ? suggested! : (options[0]?.code ?? "ca");
    }
  });

  const EMAIL_RE = /^[^\s@]+@[^\s@]+\.[^\s@]+$/;

  async function start() {
    const trimmed = email.trim();
    if (trimmed && !EMAIL_RE.test(trimmed)) {
      emailError = t("notifyEmailInvalid");
      return;
    }
    emailError = "";
    submitting = true;
    if (trimmed) {
      try {
        await notifySignup({ email: trimmed, lang: selected, uiLang });
      } catch {
        // Notification signup is best-effort; never block the feedback flow.
      }
    }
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
        void start();
      }}
    >
      <label class="field-label" for="landing-language">{t("landingLanguageLabel")}</label>
      <select id="landing-language" bind:value={selected}>
        {#each options as lang (lang.code)}
          <option value={lang.code}>{lang.name}</option>
        {/each}
      </select>

      <label class="field-label" for="landing-email">{t("notifyEmailLabel")}</label>
      <input
        id="landing-email"
        type="email"
        inputmode="email"
        autocomplete="email"
        bind:value={email}
        placeholder={t("notifyEmailPlaceholder")}
        aria-invalid={emailError ? "true" : undefined}
        aria-describedby="landing-email-hint{emailError ? ' landing-email-error' : ''}"
      />
      <p class="fineprint" id="landing-email-hint">{t("notifyEmailHint")}</p>
      {#if emailError}
        <p class="field-error" id="landing-email-error" role="alert">{emailError}</p>
      {/if}

      <div class="actions">
        <button class="primary" type="submit" disabled={submitting}>{t("landingStart")}</button>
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
  .actions {
    justify-content: flex-start;
  }
  .field-error {
    color: var(--error);
    font-size: var(--text-meta);
    margin: 6px 0 0;
  }
</style>
