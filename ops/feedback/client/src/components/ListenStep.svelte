<script lang="ts">
  import { field } from "../lib/field.svelte";
  import type { Clip } from "../types";
  import { ISSUE_ORDER, issueLabels } from "../i18n";
  import ClipPlayer from "./ClipPlayer.svelte";
  import IssuePicker from "./IssuePicker.svelte";
  import RadioChips from "./RadioChips.svelte";

  interface Props {
    form: any;
    clip: Clip;
    index: number;
    total: number;
    error: string;
    t: (key: string, params?: Record<string, string | number>) => string;
    onplay: () => void;
    onended: () => void;
    onsubmitclip: () => void;
    onback: () => void;
    onpreviousclip: () => void;
    onfieldchange: () => void;
  }

  let {
    form,
    clip,
    index,
    total,
    error,
    t,
    onplay,
    onended,
    onsubmitclip,
    onback,
    onpreviousclip,
    onfieldchange,
  }: Props = $props();

  const playCount = field(form, ["fixed", index, "playCount"]);
  const understood = field(form, ["fixed", index, "understood"]);
  const issues = field(form, ["fixed", index, "issues"]);
  const comment = field(form, ["fixed", index, "comment"]);

  const unlocked = $derived((playCount.input ?? 0) > 0);
  const showQuestions = $derived(unlocked && understood.input != null);
  const issueOptions = $derived(
    ISSUE_ORDER.map((value) => ({ value, label: t(issueLabels[value]) }))
  );
</script>

<section class="step step-active" aria-labelledby="clip-title">
  <div class="card">
    <p class="step-kicker">{t("clipProgress", { current: index + 1, total })}</p>
    <h2 id="clip-title">{t("clipTitle")}</h2>
    <p class="hint">{t("clipInstruction")}</p>

    <ClipPlayer
      src={clip.file}
      playLabel={unlocked ? t("replayClip") : t("playClip")}
      stopLabel={t("stop")}
      ariaLabel={t("clipTitle")}
      onplay={onplay}
      onended={onended}
    />

    {#if !unlocked}
      <p class="fineprint">{t("unlockHint")}</p>
    {/if}

    {#if unlocked}
      <RadioChips
        {form}
        path={["fixed", index, "understood"]}
        legend={t("understoodLegend")}
        options={[
          { value: "yes", label: t("yes") },
          { value: "partly", label: t("partly") },
          { value: "no", label: t("no") },
        ]}
        onchange={onfieldchange}
      />
    {/if}

    {#if showQuestions}
      <div class="transcript">
        <span>{t("transcriptLabel")}</span>
        <p>{clip.text}</p>
      </div>

      <IssuePicker
        {form}
        path={["fixed", index, "issues"]}
        legend={t("issuesLegend")}
        options={issueOptions}
        error={error}
        onchange={onfieldchange}
      />

      <label class="field-label" for={`clip-comment-${index}`}>{t("commentLabel")}</label>
      <textarea
        id={`clip-comment-${index}`}
        rows="2"
        maxlength="1000"
        placeholder={t("commentPlaceholder")}
        {...comment.props}
        value={comment.input ?? ""}
      ></textarea>
    {/if}

    {#if error && !showQuestions}
      <p class="notice error" role="alert">{error}</p>
    {/if}

    <div class="actions">
      <div class="actions-left">
        <button type="button" class="secondary" onclick={onback}>{t("backButton")}</button>
        {#if index > 0}
          <button type="button" class="secondary" onclick={onpreviousclip}>{t("previousClip")}</button>
        {/if}
      </div>
      <button
        type="button"
        class="primary"
        disabled={!unlocked || understood.input == null}
        onclick={onsubmitclip}
      >
        {index + 1 === total ? t("finishClips") : t("nextClip")}
      </button>
    </div>
  </div>
</section>

<style>
  .actions-left {
    display: flex;
    gap: 8px;
    flex-wrap: wrap;
  }
</style>
