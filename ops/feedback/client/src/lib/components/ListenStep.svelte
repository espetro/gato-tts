<script lang="ts">
  import { field } from "../field.svelte";
  import type { Clip } from "../types";
  import { ISSUE_ORDER, issueLabels } from "../i18n";
  import ClipPlayer from "./ClipPlayer.svelte";
  import IssuePicker from "./IssuePicker.svelte";
  import RadioChips from "./RadioChips.svelte";
  import Button from "$lib/ui/button.svelte";
  import Callout from "$lib/ui/callout.svelte";
  import Label from "$lib/ui/label.svelte";
  import Textarea from "$lib/ui/textarea.svelte";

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
  const transcriptTone = $derived<"success" | "warning" | "danger">(
    understood.input === "yes" ? "success" : understood.input === "partly" ? "warning" : "danger"
  );
  const issueOptions = $derived(
    ISSUE_ORDER.map((value) => ({ value, label: t(issueLabels[value]) }))
  );
</script>

<section class="step step-active" aria-labelledby="clip-title">
  <div class="card">
    <p class="step-kicker">{t("clipProgress", { current: index + 1, total })}</p>
    <h2 id="clip-title">{t("clipTitle")}</h2>
    <p class="hint clip-lead">{t("clipInstruction")}</p>

    <div class="player">
      <ClipPlayer
        src={clip.file}
        playLabel={unlocked ? t("replayClip") : t("playClip")}
        stopLabel={t("stop")}
        ariaLabel={t("clipTitle")}
        onplay={onplay}
        onended={onended}
      />
    </div>

    {#if !unlocked}
      <p class="fineprint">{t("unlockHint")}</p>
    {:else}
      <div class="stack-fields">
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

        {#if showQuestions}
          <Callout tone={transcriptTone} title={t("transcriptLabel")}>
            <p class="m-0 text-[16px] leading-[1.5]">{clip.text}</p>
          </Callout>

          <IssuePicker
            {form}
            path={["fixed", index, "issues"]}
            legend={t("issuesLegend")}
            options={issueOptions}
            error={error}
            onchange={onfieldchange}
          />

          <div class="field">
            <Label for={`clip-comment-${index}`}>{t("commentLabel")}</Label>
            <Textarea
              id={`clip-comment-${index}`}
              rows={3}
              maxlength={1000}
              placeholder={t("commentPlaceholder")}
              value={String(comment.input ?? "")}
              oninput={(event) => comment.onInput((event.currentTarget as HTMLTextAreaElement).value)}
              onfocus={comment.props.onfocus}
            />
          </div>
        {/if}
      </div>
    {/if}

    {#if error && !showQuestions}
      <p class="notice error" role="alert">{error}</p>
    {/if}

    <div class="actions">
      <div class="actions-left">
        <Button variant="secondary" onclick={onback}>{t("backButton")}</Button>
        {#if index > 0}
          <Button variant="secondary" onclick={onpreviousclip}>{t("previousClip")}</Button>
        {/if}
      </div>
      <Button disabled={!unlocked || understood.input == null} onclick={onsubmitclip}>
        {index + 1 === total ? t("finishClips") : t("nextClip")}
      </Button>
    </div>
  </div>
</section>

<style>
  .clip-lead {
    margin: 2px 0 0;
    max-width: 38em;
    line-height: 1.65;
    color: var(--soft);
  }
  .player {
    margin: 22px 0 8px;
  }
  .actions-left {
    display: flex;
    gap: 10px;
    flex-wrap: wrap;
  }
</style>
