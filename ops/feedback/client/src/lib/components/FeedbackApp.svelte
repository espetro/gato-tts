<script lang="ts">
  import { base } from "$app/paths";
  import { replaceState } from "$app/navigation";
  import { page } from "$app/state";
  import { onDestroy, onMount } from "svelte";
  import { createForm, getInput, setErrors, setInput } from "@formisch/svelte";
  import { feedbackSchema } from "../schema";
  import { field } from "../field.svelte";
  import { fetchProgress, saveProgress, submitFeedback, synthesizeSpeech } from "../api";
  import type { Clip, DemoLanguage, FeedbackConfig } from "../types";
  import FinishStep from "./FinishStep.svelte";
  import ListenStep from "./ListenStep.svelte";
  import StartStep from "./StartStep.svelte";
  import Stepper from "./Stepper.svelte";
  import TryStep from "./TryStep.svelte";
  import Button from "$lib/ui/button.svelte";

  interface Props {
    lang: string;
    languages: DemoLanguage[];
    langInfo: DemoLanguage | undefined;
    clips: Clip[];
    config: FeedbackConfig;
    t: (key: string, params?: Record<string, string | number>) => string;
  }

  interface FormEvent {
    type: string;
    at: number;
    payload?: unknown;
  }

  type Section = "start" | "listen" | "try" | "finish" | "thanks";

  let { lang, languages, langInfo, clips, config, t }: Props = $props();

  const initialFixed = clips.map((clip) => ({
    clipId: clip.id,
    clipHash: clip.sha256,
    voice: clip.voice,
    understood: undefined as string | undefined,
    issues: [] as string[],
    comment: "",
    model: clip.model ?? { repo: langInfo?.repo ?? null, revision: langInfo?.revision ?? null },
    playCount: 0,
    completedPlayback: false,
    responseMs: null as number | null,
  }));

  const form = createForm({
    schema: feedbackSchema,
    validate: "submit",
    initialInput: {
      sessionId: crypto.randomUUID(),
      lang,
      flowVersion: config.flowVersion,
      context: {},
      fixed: initialFixed,
      custom: {
        attempted: false,
        succeeded: false,
        skipped: false,
        voice: "female",
        speed: 1,
        text: "",
        textLength: 0,
        categories: [] as string[],
        understood: undefined,
        issues: [] as string[],
        comment: "",
        shareExactText: false,
        synthesisMs: null,
        model: { repo: langInfo?.repo ?? null, revision: langInfo?.revision ?? null },
        playCount: 0,
        completedPlayback: false,
        responseMs: null,
      },
      closing: {},
    } as any,
  });

  const setField = (path: any, input: any) => setInput(form as any, { path, input });
  const setFieldError = (path: any, message: string | null) =>
    setErrors(form as any, { path, errors: message ? [message] : null });

  // Gating fields, kept as field stores so derived state stays reactive.
  const speakerStatus = field(form, ["context", "speakerStatus"] as any);
  const playbackDevice = field(form, ["context", "playbackDevice"] as any);
  const customSkipped = field(form, ["custom", "skipped"] as any);
  const customAttempted = field(form, ["custom", "attempted"] as any);
  const customSucceeded = field(form, ["custom", "succeeded"] as any);
  const customUnderstood = field(form, ["custom", "understood"] as any);
  const customIssues = field(form, ["custom", "issues"] as any);
  const clipFields = clips.map((_, index) => ({
    understood: field(form, ["fixed", index, "understood"] as any),
    issues: field(form, ["fixed", index, "issues"] as any),
  }));

  let section = $state<Section>("start");
  let clipIndex = $state(0);
  let resumed = $state(false);
  let alreadySubmitted = $state(false);
  let submitting = $state(false);
  let submitError = $state("");
  let clipError = $state("");
  let events = $state<FormEvent[]>([]);
  let voiceWarm = $state<"idle" | "warming" | "ready" | "failed">("idle");
  let warmStarted = false;

  const startDone = $derived(speakerStatus.input != null && playbackDevice.input != null);
  const clipDone = $derived(
    clipFields.map((field) => field.understood.input != null && (field.issues.input?.length ?? 0) > 0)
  );
  const listenDone = $derived(clipDone.every(Boolean));
  const tryDone = $derived(customSkipped.input === true || customAttempted.input === true);

  const runtime = $state({
    busy: false,
    loading: false,
    progress: 0,
    ready: true,
    audioUrl: null as string | null,
    autoplay: false,
    error: "",
    info: null as { seconds: string; took: string } | null,
  });

  const playStartedAt: Record<number, number | null> = {};
  let customPlayStartedAt: number | null = null;
  let saveTimer: ReturnType<typeof setInterval> | null = null;

  function logEvent(type: string, payload?: unknown) {
    events = [...events, { type, at: Date.now(), payload }];
  }

  function warmVoice() {
    if (warmStarted || !langInfo) return;
    warmStarted = true;
    voiceWarm = "warming";
    const text = String(clips[0]?.text ?? "Hello.").trim() || "Hello.";
    synthesizeSpeech({ code: lang, voice: "female", text, speed: 1 })
      .then(() => {
        voiceWarm = "ready";
      })
      .catch(() => {
        voiceWarm = "failed";
        warmStarted = false;
      });
  }

  $effect(() => {
    if (section === "listen" || section === "try" || section === "finish") warmVoice();
  });

  function currentInput(): any {
    return getInput(form as any) ?? {};
  }

  function persist(keepalive = false) {
    if (alreadySubmitted) return;
    const input = currentInput();
    void saveProgress(
      {
        lang,
        sessionId: String(input.sessionId ?? ""),
        step: section,
        clipIndex,
        state: { input, events },
      },
      keepalive
    ).catch(() => {});
  }

  function syncUrl(next: Section, index: number) {
    const url = new URL(page.url);
    url.searchParams.set("step", next);
    url.searchParams.set("clip", String(index));
    replaceState(url, page.state);
  }

  function goTo(next: Section, index = clipIndex) {
    clipIndex = index;
    section = next;
    syncUrl(next, index);
    persist();
    logEvent("step_view", { step: next, clipIndex: index });
  }

  function firstOpenClip(): number {
    const open = clipDone.findIndex((done) => !done);
    return open >= 0 ? open : 0;
  }

  function continueStart() {
    let ok = true;
    if (speakerStatus.input == null) {
      setFieldError(["context", "speakerStatus"], t("missingAnswer"));
      ok = false;
    } else setFieldError(["context", "speakerStatus"], null);
    if (playbackDevice.input == null) {
      setFieldError(["context", "playbackDevice"], t("missingAnswer"));
      ok = false;
    } else setFieldError(["context", "playbackDevice"], null);
    if (ok) goTo("listen", firstOpenClip());
  }

  function submitClip(index: number) {
    const field = clipFields[index];
    let ok = true;
    if (field.understood.input == null) {
      setFieldError(["fixed", index, "understood"], t("missingAnswer"));
      ok = false;
    } else setFieldError(["fixed", index, "understood"], null);
    if ((field.issues.input?.length ?? 0) === 0) {
      setFieldError(["fixed", index, "issues"], t("missingIssues"));
      clipError = t("missingIssues");
      ok = false;
    } else {
      setFieldError(["fixed", index, "issues"], null);
      clipError = "";
    }
    if (!ok) return;
    const started = playStartedAt[index];
    if (started != null) setField(["fixed", index, "responseMs"], Date.now() - started);
    logEvent("clip_answered", { clipId: clips[index]?.id, understood: field.understood.input });
    if (index + 1 < clips.length) goTo("listen", index + 1);
    else goTo("try");
  }

  function backFrom(sectionName: Section) {
    if (sectionName === "finish") goTo("try");
    else if (sectionName === "try") goTo("listen", Math.max(0, clipDone.findIndex((done) => !done)));
    else if (sectionName === "listen") {
      if (clipIndex > 0) goTo("listen", clipIndex - 1);
      else goTo("start");
    }
  }

  function onClipPlay(index: number) {
    const current = Number(getInput(form as any, { path: ["fixed", index, "playCount"] } as any) ?? 0);
    setField(["fixed", index, "playCount"], current + 1);
    if (playStartedAt[index] == null) playStartedAt[index] = Date.now();
    logEvent("clip_play", { clipId: clips[index]?.id, count: current + 1 });
  }

  function onClipEnd(index: number) {
    setField(["fixed", index, "completedPlayback"], true);
  }

  async function speak() {
    const input = currentInput();
    const text = String(input.custom?.text ?? "").trim();
    if (!langInfo || !text || runtime.busy) return;
    runtime.busy = true;
    runtime.loading = true;
    runtime.error = "";
    runtime.audioUrl = null;
    runtime.autoplay = false;
    runtime.info = null;
    setField(["custom", "attempted"], true);
    setField(["custom", "succeeded"], false);
    logEvent("custom_speak", { chars: text.length });
    const started = performance.now();
    try {
      const result = await synthesizeSpeech({
        code: lang,
        voice: String(input.custom?.voice ?? "female"),
        text,
        speed: Number(input.custom?.speed ?? 1),
      });
      if (runtime.audioUrl) URL.revokeObjectURL(runtime.audioUrl);
      runtime.audioUrl = URL.createObjectURL(result.audio);
      runtime.autoplay = true;
      const took = (performance.now() - started) / 1000;
      runtime.info = {
        seconds: result.seconds != null ? result.seconds.toFixed(1) : "?",
        took: took.toFixed(2),
      };
      setField(["custom", "succeeded"], true);
      setField(["custom", "synthesisMs"], Math.round(took * 1000));
      setField(["custom", "textLength"], text.length);
      setField(["custom", "playCount"], 0);
      setField(["custom", "completedPlayback"], false);
      customPlayStartedAt = null;
      logEvent("custom_synthesized", { seconds: runtime.info.seconds });
    } catch {
      runtime.error = t("customFailed");
      setField(["custom", "succeeded"], false);
      logEvent("custom_failed");
    } finally {
      runtime.busy = false;
      runtime.loading = false;
    }
  }

  function skipCustom() {
    if (currentInput().custom?.succeeded === true) return;
    setField(["custom", "skipped"], true);
    setField(["custom", "attempted"], false);
    setField(["custom", "succeeded"], false);
    logEvent("custom_skipped");
    goTo("finish");
  }

  function continueTry() {
    const custom = currentInput().custom ?? {};
    if (custom.skipped === true) {
      goTo("finish");
      return;
    }
    if (custom.succeeded === true) {
      let ok = true;
      if (custom.understood == null) {
        setFieldError(["custom", "understood"], t("missingAnswer"));
        ok = false;
      } else setFieldError(["custom", "understood"], null);
      if ((custom.issues?.length ?? 0) === 0) {
        setFieldError(["custom", "issues"], t("missingIssues"));
        ok = false;
      } else setFieldError(["custom", "issues"], null);
      if (!ok) return;
      if (customPlayStartedAt != null) setField(["custom", "responseMs"], Date.now() - customPlayStartedAt);
    }
    goTo("finish");
  }

  function onCustomPlay() {
    const current = Number(getInput(form as any, { path: ["custom", "playCount"] } as any) ?? 0);
    setField(["custom", "playCount"], current + 1);
    if (customPlayStartedAt == null) customPlayStartedAt = Date.now();
  }

  function onCustomEnd() {
    setField(["custom", "completedPlayback"], true);
  }

  function buildPayload(): Record<string, unknown> {
    const input = currentInput();
    const custom = input.custom ?? {};
    const text = String(custom.text ?? "");
    return {
      sessionId: input.sessionId,
      lang,
      flowVersion: config.flowVersion,
      context: {
        speakerStatus: input.context?.speakerStatus,
        playbackDevice: input.context?.playbackDevice,
        ttsUse: input.context?.ttsUse ? String(input.context.ttsUse).trim() : undefined,
      },
      fixed: (input.fixed ?? []).map((row: any) => ({
        clipId: row.clipId,
        clipHash: row.clipHash,
        voice: row.voice,
        understood: row.understood,
        issues: row.issues ?? [],
        comment: row.comment ? String(row.comment).trim() : "",
        playCount: row.playCount ?? 0,
        completedPlayback: row.completedPlayback === true,
        responseMs: row.responseMs ?? null,
        model: row.model ?? null,
      })),
      custom: {
        attempted: custom.attempted === true,
        succeeded: custom.succeeded === true,
        skipped: custom.skipped === true,
        voice: custom.voice,
        speed: custom.speed,
        textLength: custom.textLength ?? text.length,
        categories: custom.categories ?? [],
        understood: custom.understood,
        issues: custom.issues ?? [],
        comment: custom.comment ? String(custom.comment).trim() : "",
        shareExactText: custom.shareExactText === true,
        text: custom.shareExactText === true ? text : undefined,
        synthesisMs: custom.synthesisMs ?? null,
        playCount: custom.playCount ?? 0,
        completedPlayback: custom.completedPlayback === true,
        responseMs: custom.responseMs ?? null,
        model: custom.model ?? null,
      },
      closing: {
        lastUse: input.closing?.lastUse,
        lastUseDetail: input.closing?.lastUseDetail ? String(input.closing.lastUseDetail).trim() : undefined,
        lastTool: input.closing?.lastTool ? String(input.closing.lastTool).trim() : undefined,
        wantsPanel: input.closing?.wantsPanel === true,
        email: input.closing?.wantsPanel === true ? input.closing?.email : undefined,
      },
      events,
    };
  }

  async function submit() {
    const input = currentInput();
    const closing = input.closing ?? {};
    let ok = true;
    if (!closing.lastUse) {
      setFieldError(["closing", "lastUse"], t("missingAnswer"));
      ok = false;
    } else setFieldError(["closing", "lastUse"], null);
    if (closing.wantsPanel === true) {
      const email = String(closing.email ?? "").trim();
      if (!email || !/^[^\s@]+@[^\s@]+\.[^\s@]+$/.test(email)) {
        setFieldError(["closing", "email"], t("emailRequiredForPanel"));
        ok = false;
      } else setFieldError(["closing", "email"], null);
    }
    if (!ok) return;

    submitting = true;
    submitError = "";
    try {
      await submitFeedback(buildPayload());
      logEvent("feedback_submitted");
      alreadySubmitted = true;
      section = "thanks";
      persist(true);
    } catch {
      submitError = t("errorGeneric");
    } finally {
      submitting = false;
    }
  }

  function mergeInput(saved: any): any {
    const base = {
      sessionId: crypto.randomUUID(),
      lang,
      flowVersion: config.flowVersion,
      context: {},
      fixed: initialFixed,
      custom: {
        attempted: false,
        succeeded: false,
        skipped: false,
        voice: "female",
        speed: 1,
        text: "",
        textLength: 0,
        categories: [],
        understood: undefined,
        issues: [],
        comment: "",
        shareExactText: false,
        synthesisMs: null,
        model: { repo: langInfo?.repo ?? null, revision: langInfo?.revision ?? null },
        playCount: 0,
        completedPlayback: false,
        responseMs: null,
      },
      closing: {},
    };
    if (!saved || typeof saved !== "object") return base;
    return {
      ...base,
      ...saved,
      context: { ...base.context, ...(saved.context ?? {}) },
      fixed: base.fixed.map((row, index) => ({ ...row, ...(saved.fixed?.[index] ?? {}) })),
      custom: { ...base.custom, ...(saved.custom ?? {}) },
      closing: { ...base.closing, ...(saved.closing ?? {}) },
    };
  }

  function restoreSection(savedStep: unknown, savedClip: unknown) {
    const step = String(savedStep ?? "start");
    if (step === "finish" && listenDone && tryDone) return goTo("finish");
    if (step === "try" && listenDone) return goTo("try");
    if ((step === "listen" || step === "try" || step === "finish") && startDone) {
      return goTo("listen", Math.min(Math.max(0, Number(savedClip) || 0), clips.length - 1));
    }
    goTo("start");
  }

  onMount(async () => {
    try {
      const response = await fetchProgress(lang);
      if (response.completed) {
        alreadySubmitted = true;
        section = "thanks";
        return;
      }
      const state = response.draft?.state as any;
      const urlStep = page.url.searchParams.get("step");
      const urlClip = page.url.searchParams.get("clip");
      if (state?.input) {
        const merged = mergeInput(state.input);
        setInput(form as any, { input: merged });
        events = Array.isArray(state.events) ? state.events : [];
        resumed = true;
      }
      const hasUrlState = urlStep != null && ["start", "listen", "try", "finish"].includes(urlStep);
      const step = hasUrlState ? urlStep : (response.draft?.step ?? state?.step);
      const clip = hasUrlState ? Number(urlClip) : (response.draft?.clipIndex ?? state?.clipIndex);
      restoreSection(step, clip);
    } catch {
      // Progress restore is best-effort; the form still works without it.
    }
    saveTimer = setInterval(() => persist(false), 4000);
    window.addEventListener("pagehide", () => persist(true));
  });

  onDestroy(() => {
    if (saveTimer) clearInterval(saveTimer);
    if (runtime.audioUrl) URL.revokeObjectURL(runtime.audioUrl);
  });

  const flowSteps = $derived([
    { id: "start", label: t("stepStart") },
    { id: "listen", label: t("stepListen") },
    { id: "try", label: t("stepTry") },
    { id: "finish", label: t("stepFinish") },
  ] as const);
  const flowIndex = $derived(Math.max(0, flowSteps.findIndex((step) => step.id === section)));
  const stepStates = $derived([
    { id: "start", label: t("stepStart"), enabled: true },
    { id: "listen", label: t("stepListen"), enabled: startDone },
    { id: "try", label: t("stepTry"), enabled: listenDone },
    { id: "finish", label: t("stepFinish"), enabled: tryDone },
  ]);

  function selectStep(index: number) {
    const step = stepStates[index];
    if (!step?.enabled) return;
    if (step.id === "listen") goTo("listen", firstOpenClip());
    else if (step.id === "start") goTo("start");
    else goTo(step.id as Section);
  }
  const progressValue = $derived(
    section === "listen" && clips.length
      ? ((flowIndex + clipIndex / clips.length) / (flowSteps.length - 1)) * 100
      : (flowIndex / (flowSteps.length - 1)) * 100
  );
  const progressDetail = $derived(
    section === "listen"
      ? t("progressDetailListen", {
          step: flowIndex + 1,
          steps: flowSteps.length,
          current: clipIndex + 1,
          total: clips.length,
        })
      : t("progressDetail", { current: flowIndex + 1, total: flowSteps.length })
  );

  const currentClip = $derived(clips[clipIndex]);
  const canContinueTry = $derived(
    customSkipped.input === true ||
      (customAttempted.input === true &&
        (customSucceeded.input !== true || (customUnderstood.input != null && (customIssues.input?.length ?? 0) > 0)))
  );
</script>

<svelte:head>
  <title>{t("pageTitle")}</title>
</svelte:head>

{#if alreadySubmitted && section === "thanks"}
  <main class="shell">
    <section class="card">
      <p class="eyebrow lang-badge">{langInfo?.name ?? lang}</p>
      <h1>{t("thanksTitle")}</h1>
      <p>{t("thanksBody")}</p>
      <p><Button href={`${base}/`}>{t("landingStart")}</Button></p>
    </section>
  </main>
{:else}
  <main class="shell">
    <header class="hero">
      <h1 class="flow-title">{t("pageTitle")}</h1>
    </header>

    <Stepper
      label={flowSteps[flowIndex]?.label ?? t("progressLabel")}
      detail={progressDetail}
      value={progressValue}
      ariaLabel={t("progressLabel")}
      badge={langInfo?.name ?? lang}
      steps={stepStates}
      currentIndex={flowIndex}
      onselect={selectStep}
    />

    {#if section === "start"}
      <StartStep
        {form}
        lang={lang}
        langName={langInfo?.name ?? lang}
        languages={languages}
        {resumed}
        {t}
        oncontinue={continueStart}
      />
    {:else if section === "listen" && currentClip}
      {#key clipIndex}
      <ListenStep
        {form}
        clip={currentClip}
        index={clipIndex}
        total={clips.length}
        error={clipError}
        {t}
        onplay={() => onClipPlay(clipIndex)}
        onended={() => onClipEnd(clipIndex)}
        onsubmitclip={() => submitClip(clipIndex)}
        onback={() => backFrom("listen")}
        onpreviousclip={() => goTo("listen", Math.max(0, clipIndex - 1))}
        onfieldchange={() => {
          clipError = "";
        }}
      />
      {/key}
    {:else if section === "try"}
      <TryStep
        {form}
        voiceStatus={voiceWarm}
        langInfo={langInfo}
        runtime={runtime}
        canContinue={canContinueTry}
        {t}
        onspeak={speak}
        onskip={skipCustom}
        oncontinue={continueTry}
        onback={() => backFrom("try")}
        onAudioPlay={onCustomPlay}
        onAudioEnd={onCustomEnd}
      />
    {:else if section === "finish"}
      <FinishStep
        {form}
        {t}
        submitting={submitting}
        submitError={submitError}
        onsubmit={submit}
        onback={() => backFrom("finish")}
      />
    {/if}
  </main>
{/if}
