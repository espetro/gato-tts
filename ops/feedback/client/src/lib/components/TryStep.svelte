<script lang="ts">
  import { field } from "../field.svelte";
  import { ISSUE_ORDER, issueLabels } from "../i18n";
  import type { DemoLanguage } from "../types";
  import CheckChips from "./CheckChips.svelte";
  import ClipPlayer from "./ClipPlayer.svelte";
  import IssuePicker from "./IssuePicker.svelte";
  import RadioChips from "./RadioChips.svelte";
  import Button from "$lib/ui/button.svelte";
  import Label from "$lib/ui/label.svelte";
  import Slider from "$lib/ui/slider.svelte";
  import Checkbox from "$lib/ui/checkbox.svelte";
  import Skeleton from "$lib/ui/skeleton.svelte";
  import Textarea from "$lib/ui/textarea.svelte";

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
    voiceStatus?: "idle" | "warming" | "ready" | "failed";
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
    voiceStatus = "idle",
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
  let questionsShown = $state(false);
  $effect(() => {
    if (unlocked) questionsShown = true;
  });
  const showLoading = $derived(runtime.loading || (!runtime.ready && !runtime.error));
  const issueOptions = $derived(ISSUE_ORDER.map((value) => ({ value, label: t(issueLabels[value]) })));
  const categoryOptions = $derived([
    { value: "ordinary-words", label: t("catOrdinary") },
    { value: "numbers", label: t("catNumbers") },
    { value: "names-foreign-words", label: t("catNames") },
    { value: "punctuation", label: t("catPunctuation") },
  ]);

</script>

<section class="step step-active" aria-labelledby="custom-title">
  <div class="card">
    <p class="step-kicker">{t("customKicker")}</p>
    <h2 id="custom-title">{t("customTitle")}</h2>
    <p class="hint">{t("customBody")}</p>

    {#if voiceStatus === "warming"}
      <p class="voice-status" role="status"><span class="voice-dot warming" aria-hidden="true"></span>{t("voiceWarming")}</p>
    {:else if voiceStatus === "ready"}
      <p class="voice-status ready" role="status"><span class="voice-dot ready" aria-hidden="true"></span>{t("voiceReady")}</p>
    {:else if voiceStatus === "failed"}
      <p class="voice-status">{t("voiceWarmFailed")}</p>
    {/if}

    <div class="stack-fields">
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
        <div class="field speed-control">
          <Label for="speed">{t("speedLabel")}</Label>
          <Slider
            min={0.5}
            max={2}
            step={0.05}
            value={speedValue}
            disabled={runtime.busy}
            ariaLabel={t("speedLabel")}
            ariaValuetext={`${Number(speedValue.toFixed(2))}×`}
            onValueChange={(next) => speed.onInput(next)}
          />
          <output id="speed-value" class="speed-value">{Number(speedValue.toFixed(2))}×</output>
        </div>
      </div>

      <div class="field">
        <Label for="custom-text">{t("textLabel")}</Label>
        <textarea
          id="custom-text"
          rows="3"
          maxlength="500"
          {...text.props}
          value={textValue}
        ></textarea>
      </div>
    </div>

    <div class="actions speak-actions">
      <Button disabled={runtime.busy || !runtime.ready || !textValue.trim()} onclick={onspeak}>
        {runtime.busy ? t("speakingButton") : t("speakButton")}
      </Button>
    </div>

    {#if runtime.error}
      <p class="notice error" role="alert">{runtime.error}</p>
    {/if}

    <div class="player-box">
      {#if runtime.audioUrl}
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
      {:else if runtime.busy || showLoading}
        <div class="player-skeleton" role="status" aria-label={t("speakingButton")}>
          <Skeleton class="h-16 w-full rounded-xl" />
          {#if showLoading}
            <p class="fineprint m-0">{t("loadingVoice")}{runtime.progress ? ` ${runtime.progress}%` : ""}</p>
          {:else}
            <Skeleton class="h-3 w-48" />
          {/if}
        </div>
      {:else}
        <p class="fineprint player-idle">{t("playerIdleHint")}</p>
      {/if}
    </div>

    <p class="fineprint" class:invisible={!(succeeded.input === true && !unlocked)}>
      {succeeded.input === true && !unlocked ? t("customNextHint") : "\u00a0"}
    </p>

    {#if questionsShown}
      <div class="stack-fields">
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
        <div class="field">
          <Label for="custom-comment">{t("commentLabel")}</Label>
          <Textarea
            id="custom-comment"
            rows={2}
            maxlength={1000}
            placeholder={t("commentPlaceholder")}
            value={String(comment.input ?? "")}
            oninput={(event) => comment.onInput((event.currentTarget as HTMLTextAreaElement).value)}
            onfocus={comment.props.onfocus}
          />
        </div>
        <div class="field">
          <label class="share-text">
            <Checkbox
              checked={share.input === true}
              onCheckedChange={(next) => share.onInput(next)}
            />
            <span>{t("shareTextLabel")}</span>
          </label>
          <p class="fineprint">{t("shareTextHelp")}</p>
        </div>
      </div>
    {/if}

    <div class="actions">
      <div class="actions-left">
        <Button variant="secondary" onclick={onback}>{t("backButton")}</Button>
        <Button variant="secondary" onclick={onskip} disabled={succeeded.input === true}>{t("skipCustom")}</Button>
      </div>
      <Button disabled={!canContinue} onclick={oncontinue}>{t("continueButton")}</Button>
    </div>
  </div>
</section>

<style>
  .voice-status {
    display: flex;
    align-items: center;
    gap: 8px;
    margin: -8px 0 18px;
    color: var(--muted-strong);
    font-size: var(--text-meta);
    font-weight: 600;
  }
  .voice-status.ready {
    color: var(--live);
  }
  .voice-dot {
    flex: 0 0 auto;
    width: 8px;
    height: 8px;
    border-radius: 999px;
    background: var(--muted-strong);
  }
  .voice-dot.warming {
    background: var(--accent);
    animation: voice-pulse 1.2s ease-in-out infinite;
  }
  .voice-dot.ready {
    background: var(--live);
  }
  @keyframes voice-pulse {
    0%, 100% { opacity: 1; }
    50% { opacity: 0.35; }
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
    display: grid;
    gap: 10px;
    min-height: 130px;
    align-content: start;
    margin: 18px 0;
    padding: 14px;
    border-radius: var(--radius-md);
    background: var(--accent-soft);
  }
  .player-skeleton {
    display: grid;
    gap: 10px;
  }
</style>
