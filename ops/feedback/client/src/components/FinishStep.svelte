<script lang="ts">
  import { field } from "../lib/field.svelte";
  import LastUseRange from "./LastUseRange.svelte";

  interface Props {
    form: any;
    t: (key: string, params?: Record<string, string | number>) => string;
    submitting: boolean;
    submitError: string;
    onsubmit: () => void;
    onback: () => void;
  }

  let { form, t, submitting, submitError, onsubmit, onback }: Props = $props();

  const detail = field(form, ["closing", "lastUseDetail"]);
  const tool = field(form, ["closing", "lastTool"]);
  const wantsPanel = field(form, ["closing", "wantsPanel"]);
  const email = field(form, ["closing", "email"]);

  const lastUseOptions = $derived([
    { value: "today", label: t("lastUseToday") },
    { value: "this-week", label: t("lastUseThisWeek") },
    { value: "this-month", label: t("lastUseThisMonth") },
    { value: "longer-ago", label: t("lastUseOlder") },
    { value: "never", label: t("lastUseNever") },
    { value: "prefer-not-to-say", label: t("lastUsePreferNot") },
  ]);
</script>

<section class="step step-active" aria-labelledby="finish-title">
  <div class="card">
    <p class="step-kicker">{t("stepFinish")}</p>
    <h2 id="finish-title">{t("closingTitle")}</h2>

    <LastUseRange
      {form}
      path={["closing", "lastUse"]}
      label={t("lastUseLabel")}
      options={lastUseOptions}
      emptyLabel={t("noAnswer")}
    />

    <label class="field-label" for="closing-detail">{t("lastUseDetailLabel")}</label>
    <input
      id="closing-detail"
      type="text"
      maxlength="300"
      {...detail.props}
      value={detail.input ?? ""}
    />

    <label class="field-label" for="closing-tool">{t("lastToolLabel")}</label>
    <input
      id="closing-tool"
      type="text"
      maxlength="200"
      {...tool.props}
      value={tool.input ?? ""}
    />

    <label class="share-text">
      <input
        type="checkbox"
        checked={wantsPanel.input === true}
        onfocus={wantsPanel.props.onfocus}
        onchange={() => wantsPanel.onInput(!(wantsPanel.input === true))}
      />
      <span>{t("panelLabel")}</span>
    </label>

    {#if wantsPanel.input === true}
      <label class="field-label" for="closing-email">{t("emailLabel")}</label>
      <input
        id="closing-email"
        type="email"
        autocomplete="email"
        maxlength="200"
        {...email.props}
        value={email.input ?? ""}
      />
      <p class="fineprint">{t("emailHelp")}</p>
      {#if email.errors}
        <p class="field-error" role="alert">{email.errors[0]}</p>
      {/if}
    {/if}

    {#if submitError}
      <p class="notice error" role="alert">{submitError}</p>
    {/if}

    <div class="actions">
      <button type="button" class="secondary" onclick={onback} disabled={submitting}>{t("backButton")}</button>
      <button type="button" class="primary" disabled={submitting} onclick={onsubmit}>
        {submitting ? t("submittingButton") : t("submitButton")}
      </button>
    </div>
  </div>
</section>
