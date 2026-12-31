<script lang="ts">
  import { field } from "../field.svelte";
  import { LANGUAGE_NAMES } from "../i18n";
  import LanguageCallout from "./LanguageCallout.svelte";
  import LastUseRange from "./LastUseRange.svelte";
  import Button from "$lib/ui/button.svelte";
  import Label from "$lib/ui/label.svelte";
  import Select from "$lib/ui/select.svelte";
  import TextField from "$lib/ui/text-field.svelte";
  import Callout from "$lib/ui/callout.svelte";

  interface Props {
    form: any;
    lang: string;
    langName: string;
    languages: { code: string; name: string }[];
    resumed: boolean;
    t: (key: string, params?: Record<string, string | number>) => string;
    oncontinue: () => void;
  }

  let { form, lang, langName, languages, resumed, t, oncontinue }: Props = $props();
  const ttsUse = field(form, ["context", "ttsUse"]);
  const device = field(form, ["context", "playbackDevice"]);
  const options = $derived(
    languages.map((item) => ({ code: item.code, name: LANGUAGE_NAMES[item.code] ?? item.name }))
  );
  const speakerOptions = $derived([
    { value: "learner", label: t("speakerLearner") },
    { value: "fluent", label: t("speakerFluent") },
    { value: "native", label: t("speakerNative") },
  ]);
  const deviceItems = $derived([
    { value: "headphones", label: t("deviceHeadphones") },
    { value: "phone-speaker", label: t("devicePhone") },
    { value: "computer-speaker", label: t("deviceComputer") },
  ]);
</script>

<section class="step step-active" aria-labelledby="start-title">
  <div class="card">
    <LanguageCallout
      current={lang}
      languages={options}
      callout={t("languageCallout")}
      body={t("languageCalloutBody", { name: langName })}
      switchLabel={t("languageSwitch")}
      ariaLabel={t("languageLabel")}
    />
    {#if resumed}
      <Callout tone="info" title={t("resumed")} class="mb-4" />
    {/if}
    <h2 id="start-title">{t("introTitle")}</h2>
    <p class="start-body">{t("startBody")}</p>

    <div class="stack-fields">
      <LastUseRange
        {form}
        path={["context", "speakerStatus"]}
        label={t("speakerLabel")}
        options={speakerOptions}
        emptyLabel={t("noAnswer")}
      />

      <div class="field">
        <Label for="playback-device">{t("deviceLabel")}</Label>
        <Select
          id="playback-device"
          items={deviceItems}
          value={String(device.input ?? "")}
          placeholder={t("selectPlaceholder")}
          ariaLabel={t("deviceLabel")}
          onValueChange={(value) => device.onInput(value)}
        />
        {#if device.errors}
          <p class="field-error" role="alert">{device.errors[0]}</p>
        {/if}
      </div>

      <div class="field">
        <Label for="tts-use">{t("ttsUseLabel")}</Label>
        <TextField
          id="tts-use"
          maxlength={300}
          placeholder={t("ttsUsePlaceholder")}
          value={String(ttsUse.input ?? "")}
          oninput={(event) => ttsUse.onInput((event.currentTarget as HTMLInputElement).value)}
          onfocus={ttsUse.props.onfocus}
        />
      </div>
    </div>

    <div class="actions">
      <span></span>
      <Button type="button" onclick={oncontinue}>{t("continueButton")}</Button>
    </div>
    <p class="privacy-note">{t("privacyNote")}</p>
  </div>
</section>

<style>
  .start-body {
    max-width: 38em;
    margin: 6px 0 0;
    line-height: 1.65;
    color: var(--soft);
  }
  .field-error {
    color: var(--error);
    font-size: var(--text-meta);
    margin: 0;
  }
  .privacy-note {
    margin: 16px 0 0;
    color: var(--muted-strong);
    font-size: var(--text-meta);
    line-height: 1.55;
  }
</style>
