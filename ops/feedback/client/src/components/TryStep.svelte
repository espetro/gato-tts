<script lang="ts">
  import { field } from "../lib/field.svelte";
  import { ISSUE_ORDER, issueLabels } from "../i18n";
  import type { DemoLanguage } from "../types";
  import CheckChips from "./CheckChips.svelte";
  import ClipPlayer from "./ClipPlayer.svelte";
  import IssuePicker from "./IssuePicker.svelte";
  import RadioChips from "./RadioChips.svelte";

  interface Runtime {
    busy: boolean;
    loading: boolean;
    progress: number;
    ready: boolean;
    audioUrl: string | null;
    autoplay: boolean;
    error: string;
    info: { seconds: string; took: string } | null;
  }

  interface Props {
    form: any;
    langInfo: DemoLanguage | undefined;
    runtime: Runtime;
    canContinue: boolean;
    t: (key: string, params?: Record<string, string | number>) => string;
    onspeak: () => void;
    onskip: () => void;
    oncontinue: () => void;
    onback: () => void;
    onAudioPlay: () => void;
    onAudioEnd: () => void;
  }

  let {
    form,
    langInfo,
    runtime,
    canContinue,
    t,
    onspeak,
    onskip,
    oncontinue,
    onback,
    onAudioPlay,
    onAudioEnd,
  }: Props = $props();

  const voice = field(form, ["custom", "voice"]);
  const speed = field(form, ["custom", "speed"]);
  const text = field(form, ["custom", "text"]);
  const succeeded = field(form, ["custom", "succeeded"]);
  const playCount = field(form, ["custom", "playCount"]);
  const understood = field(form, ["custom", "understood"]);
  const categories = field(form, ["custom", "categories"]);
  const issues = field(form, ["custom", "issues"]);
  const comment = field(form, ["custom", "comment"]);
  const share = field(form, ["custom", "shareExactText"]);

  const textValue = $derived(String(text.input ?? ""));
  const speedValue = $derived(Number(speed.input ?? 1));
  const unlocked = $derived(succeeded.input === true && (playCount.input ?? 0) > 0);
  const showLoading = $derived(runtime.loading || (!runtime.ready && !runtime.error));
  const issueOptions = $derived(ISSUE_ORDER.map((value) => ({ value, label: t(issueLabels[value]) })));
  const categoryOptions = $derived([
    { value: "ordinary-words", label: t("catOrdinary") },
    { value: "numbers", label: t("catNumbers") },
    { value: "names-foreign-words", label: t("catNames") },
    { value: "punctuation", label: t("catPunctuation") },
  ]);

  function chooseSpeed(event: Event) {
    speed.onInput(Number((event.currentTarget as HTMLInputElement).value));
  }
</script>

<section class="step step-active" aria-labelledby="custom-title">
  <div class="card">
    <p class="step-kicker">{t("customKicker")}</p>
    <h2 id="custom-title">{t("customTitle")}</h2>
    <p class="hint">{t("customBody")}</p>

    {#if showLoading}
      <div class="loading" role="status">
        <span>{t("loadingVoice")}{runtime.progress ? ` ${runtime.progress}%` : ""}</span>
        <progress max="100" value={runtime.progress}></progress>
      </div>
    {/if}

    <div class="two-col">
      <RadioChips
        {form}
        path={["custom", "voice"]}
        legend={t("voiceLabel")}
        options={[
          { value: "female", label: t("female") },
          { value: "male", label: t("male") },
        ]}
      />
      <div class="speed-control">
        <label class="field-label" for="speed">{t("speedLabel")}</label>
        <input
          id="speed"
          type="range"
          min="0.5"
          max="2"
          step="0.05"
          value={speedValue}
          disabled={runtime.busy}
          aria-describedby="speed-value"
          oninput={chooseSpeed}
          onfocus={speed.props.onfocus}
          onblur={speed.props.onblur}
        />
        <output id="speed-value" class="speed-value" for="speed">{Number(speedValue.toFixed(2))}×</output>
      </div>
    </div>

    <label class="field-label" for="custom-text">{t("textLabel")}</label>
    <textarea
      id="custom-text"
      rows="3"
      maxlength="500"
      {...text.props}
      value={textValue}
    ></textarea>

    <div class="actions speak-actions">
      <button
        type="button"
        class="primary"
        disabled={runtime.busy || !runtime.ready || !textValue.trim()}
        onclick={onspeak}
      >
        {runtime.busy ? t("speakingButton") : t("speakButton")}
      </button>
    </div>

    {#if runtime.error}
      <p class="notice error" role="alert">{runtime.error}</p>
    {/if}

    {#if runtime.audioUrl}
      <div class="player-box">
        <ClipPlayer
          src={runtime.audioUrl}
          playLabel={t("play")}
          stopLabel={t("stop")}
          ariaLabel={t("customAudioLabel")}
          autoplay={runtime.autoplay}
          onplay={onAudioPlay}
          onended={onAudioEnd}
        />
        {#if runtime.info}
          <p class="fineprint">{t("madeIn", runtime.info)}</p>
        {/if}
      </div>
    {/if}

    {#if succeeded.input === true && !unlocked}
      <p class="fineprint">{t("customNextHint")}</p>
    {/if}

    {#if unlocked}
      <RadioChips
        {form}
        path={["custom", "understood"]}
        legend={t("understoodLegend")}
        options={[
          { value: "yes", label: t("yes") },
          { value: "partly", label: t("partly") },
          { value: "no", label: t("no") },
        ]}
      />
      <CheckChips
        {form}
        path={["custom", "categories"]}
        legend={t("categoriesLegend")}
        options={categoryOptions}
      />
      <IssuePicker
        {form}
        path={["custom", "issues"]}
        legend={t("issuesLegend")}
        options={issueOptions}
      />
      <label class="field-label" for="custom-comment">{t("commentLabel")}</label>
      <textarea
        id="custom-comment"
        rows="2"
        maxlength="1000"
        placeholder={t("commentPlaceholder")}
        {...comment.props}
        value={comment.input ?? ""}
      ></textarea>
      <label class="share-text">
        <input
          type="checkbox"
          checked={share.input === true}
          onfocus={share.props.onfocus}
          onchange={() => share.onInput(!(share.input === true))}
        />
        <span>{t("shareTextLabel")}</span>
      </label>
      <p class="fineprint">{t("shareTextHelp")}</p>
    {/if}

    <div class="actions">
      <div class="actions-left">
        <button type="button" class="secondary" onclick={onback}>{t("backButton")}</button>
        <button
          type="button"
          class="secondary"
          onclick={onskip}
          disabled={succeeded.input === true}
        >{t("skipCustom")}</button>
      </div>
      <button type="button" class="primary" disabled={!canContinue} onclick={oncontinue}>
        {t("continueButton")}
      </button>
    </div>
  </div>
</section>

<style>
  .loading {
    margin: 16px 0;
    color: var(--muted-strong);
    font-size: var(--text-meta);
  }
  .speak-actions {
    justify-content: flex-start;
  }
  .actions-left {
    display: flex;
    gap: 8px;
    flex-wrap: wrap;
  }
  .player-box {
    margin: 18px 0;
    padding: 14px;
    border-radius: var(--radius-md);
    background: var(--accent-soft);
  }
</style>
