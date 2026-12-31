<script lang="ts">
  import { field } from "../field.svelte";
  import Button from "$lib/ui/button.svelte";
  import Label from "$lib/ui/label.svelte";
  import Select from "$lib/ui/select.svelte";
  import TextField from "$lib/ui/text-field.svelte";
  import Checkbox from "$lib/ui/checkbox.svelte";

  interface Props {
    form: any;
    t: (key: string, params?: Record<string, string | number>) => string;
    submitting: boolean;
    submitError: string;
    onsubmit: () => void;
    onback: () => void;
  }

  let { form, t, submitting, submitError, onsubmit, onback }: Props = $props();

  const lastUse = field(form, ["closing", "lastUse"]);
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

    <div class="stack-fields">
    <div class="field">
    <Label for="closing-last-use">{t("lastUseLabel")}</Label>
    <Select
      id="closing-last-use"
      items={lastUseOptions}
      value={String(lastUse.input ?? "")}
      placeholder={t("noAnswer")}
      class="rounded-full!"
      onValueChange={(next) => lastUse.onInput(next)}
    />
    {#if lastUse.errors}
      <p class="field-error" role="alert">{lastUse.errors[0]}</p>
    {/if}
    </div>

    <div class="field">
    <Label for="closing-detail">{t("lastUseDetailLabel")}</Label>
    <TextField
      id="closing-detail"
      maxlength={300}
      value={String(detail.input ?? "")}
      oninput={(event) => detail.onInput((event.currentTarget as HTMLInputElement).value)}
    />
    </div>

    <div class="field">
    <Label for="closing-tool">{t("lastToolLabel")}</Label>
    <TextField
      id="closing-tool"
      maxlength={200}
      value={String(tool.input ?? "")}
      oninput={(event) => tool.onInput((event.currentTarget as HTMLInputElement).value)}
    />
    </div>

    <label class="share-text">
      <Checkbox
        checked={wantsPanel.input === true}
        onCheckedChange={(next) => wantsPanel.onInput(next)}
      />
      <span>{t("panelLabel")}</span>
    </label>

    {#if wantsPanel.input === true}
      <div class="field">
        <Label for="closing-email">{t("emailLabel")}</Label>
        <TextField
          id="closing-email"
          type="email"
          autocomplete="email"
          maxlength={200}
          value={String(email.input ?? "")}
          oninput={(event) => email.onInput((event.currentTarget as HTMLInputElement).value)}
        />
        <p class="fineprint">{t("emailHelp")}</p>
        {#if email.errors}
          <p class="field-error" role="alert">{email.errors[0]}</p>
        {/if}
      </div>
    {/if}

    {#if submitError}
      <p class="notice error" role="alert">{submitError}</p>
    {/if}
    </div>

    <div class="actions">
      <Button variant="secondary" disabled={submitting} onclick={onback}>{t("backButton")}</Button>
      <Button disabled={submitting} onclick={onsubmit}>
        {submitting ? t("submittingButton") : t("submitButton")}
      </Button>
    </div>
  </div>
</section>
