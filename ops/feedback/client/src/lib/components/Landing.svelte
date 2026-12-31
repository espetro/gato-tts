<script lang="ts">
  import { base } from "$app/paths";
  import { notifySignup } from "../api";
  import { LANGUAGE_NAMES } from "../i18n";
  import Button from "$lib/ui/button.svelte";
  import Label from "$lib/ui/label.svelte";
  import Select from "$lib/ui/select.svelte";
  import TextField from "$lib/ui/text-field.svelte";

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
    location.href = `${base}/${selected}`;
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
      class="stack-fields"
      onsubmit={(event) => {
        event.preventDefault();
        void start();
      }}
    >
      <div class="field">
        <Label for="landing-language">{t("landingLanguageLabel")}</Label>
        <Select
          id="landing-language"
          items={options.map((lang) => ({ value: lang.code, label: lang.name }))}
          bind:value={selected}
          ariaLabel={t("landingLanguageLabel")}
        />
      </div>

      <div class="field">
        <Label for="landing-email">{t("notifyEmailLabel")}</Label>
        <TextField
          id="landing-email"
          type="email"
          inputmode="email"
          autocomplete="email"
          bind:value={email}
          placeholder={t("notifyEmailPlaceholder")}
          invalid={Boolean(emailError)}
          describedby="landing-email-hint{emailError ? ' landing-email-error' : ''}"
        />
        <p class="fineprint" id="landing-email-hint">{t("notifyEmailHint")}</p>
        {#if emailError}
          <p class="field-error" id="landing-email-error" role="alert">{emailError}</p>
        {/if}
      </div>

      <div class="actions">
        <Button type="submit" disabled={submitting}>{t("landingStart")}</Button>
      </div>
    </form>
  </section>
</main>

<style>
  .landing {
    padding-top: 36px;
  }
  .eyebrow {
    margin-bottom: 10px;
  }
  h1 {
    max-width: 14ch;
  }
  .lead {
    max-width: 36em;
    margin: 16px 0 0;
    font-size: var(--text-lead);
    line-height: 1.6;
    color: var(--soft);
  }
  .landing-facts {
    display: flex;
    flex-wrap: wrap;
    gap: 10px;
    margin: 28px 0 8px;
  }
  .fact {
    display: inline-flex;
    flex-direction: column;
    gap: 4px;
    padding: 12px 16px;
    border-radius: 14px;
    background: var(--elevated);
  }
  .fact strong {
    font-family: var(--font-display);
    font-size: 1.15rem;
    line-height: 1.15;
    letter-spacing: -0.03em;
  }
  .fact span {
    color: var(--muted-strong);
    font-size: var(--text-meta);
    line-height: 1.35;
  }
  .fact-time {
    background: var(--accent-soft);
  }
  .landing-grid {
    display: grid;
    gap: 28px;
    margin: 32px 0 8px;
  }
  .landing-grid p {
    margin: 0;
  }
  .actions {
    justify-content: flex-start;
    margin-top: 8px;
  }
  .field-error {
    color: var(--error);
    font-size: var(--text-meta);
    margin: 4px 0 0;
  }
</style>
