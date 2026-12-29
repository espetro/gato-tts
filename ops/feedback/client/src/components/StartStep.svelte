<script lang="ts">
  import { field } from "../lib/field.svelte";
  import { LANGUAGE_NAMES } from "../i18n";
  import LanguageCallout from "./LanguageCallout.svelte";
  import RadioChips from "./RadioChips.svelte";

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
  const options = $derived(
    languages.map((item) => ({ code: item.code, name: LANGUAGE_NAMES[item.code] ?? item.name }))
  );
</script>

<section class="step step-active" aria-labelledby="start-title">
  <div class="card intro-card">
    <div class="wave-mark" aria-hidden="true"><i></i><i></i><i></i><i></i><i></i><i></i><i></i></div>
    <LanguageCallout
      current={lang}
      currentName={langName}
      languages={options}
      callout={t("languageCallout")}
      switchLabel={t("languageSwitch")}
      ariaLabel={t("languageLabel")}
    />
    {#if resumed}
      <p class="notice info" role="status">{t("resumed")}</p>
    {/if}
    <h2 id="start-title">{t("introTitle")}</h2>
    <p>{t("startBody")}</p>

    <RadioChips
      {form}
      path={["context", "speakerStatus"]}
      legend={t("speakerLabel")}
      options={[
        { value: "native", label: t("speakerNative") },
        { value: "fluent", label: t("speakerFluent") },
        { value: "learner", label: t("speakerLearner") },
      ]}
    />
    <RadioChips
      {form}
      path={["context", "playbackDevice"]}
      legend={t("deviceLabel")}
      options={[
        { value: "headphones", label: t("deviceHeadphones") },
        { value: "phone-speaker", label: t("devicePhone") },
        { value: "computer-speaker", label: t("deviceComputer") },
      ]}
    />

    <label class="field-label" for="tts-use">{t("ttsUseLabel")}</label>
    <input
      id="tts-use"
      type="text"
      maxlength="300"
      placeholder={t("ttsUsePlaceholder")}
      {...ttsUse.props}
      value={ttsUse.input ?? ""}
    />

    <div class="actions">
      <span></span>
      <button type="button" class="primary" onclick={oncontinue}>{t("continueButton")}</button>
    </div>
    <p class="fineprint">{t("privacyNote")}</p>
  </div>
</section>
