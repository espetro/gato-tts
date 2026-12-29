import { issueLabels, translations } from "./i18n.js";

const $ = (id) => document.getElementById(id);
const ISSUE_ORDER = Object.keys(issueLabels);
const METER_ORDER = ["welcome", "clips", "custom", "closing"];
const LANGUAGE_NAMES = {
  ca: "Català",
  eu: "Euskara",
  gl: "Galego",
  nl: "Nederlands",
  pl: "Polski",
};

const state = {
  config: null,
  clipManifest: null,
  demoLanguages: [],
  lang: "en",
  sessionId: crypto.randomUUID(),
  events: [],
  context: {},
  fixedAnswers: [],
  custom: { attempted: false, skipped: false },
  customSourceText: "",
  clipIndex: 0,
  clipPlayback: null,
  worker: null,
  ready: new Set(),
  request: 0,
  busy: false,
  customPlayback: null,
  turnstileWidget: null,
};

function t(key, params = {}) {
  const table = translations[state.lang] || translations.en;
  let text = table[key] ?? translations.en[key] ?? key;
  for (const [name, value] of Object.entries(params)) text = text.replaceAll(`{${name}}`, String(value));
  return text;
}

function logEvent(type, payload = {}) {
  state.events.push({ type, at: Date.now(), payload });
}

async function getJson(url, optional = false) {
  try {
    const response = await fetch(url, { cache: "no-store" });
    if (!response.ok) throw new Error(`${response.status} ${url}`);
    return await response.json();
  } catch (error) {
    if (optional) return null;
    throw error;
  }
}

function currentLanguageInfo() {
  return state.demoLanguages.find((lang) => lang.code === state.lang) ?? state.demoLanguages[0];
}

function currentClips() {
  const group = state.clipManifest?.languages?.find((lang) => lang.lang === state.lang);
  return group?.clips ?? [];
}

function buildIssueInputs() {
  for (const group of document.querySelectorAll("[data-issues]")) {
    const kind = group.dataset.issues;
    group.replaceChildren(...ISSUE_ORDER.map((value) => {
      const input = document.createElement("input");
      input.type = "checkbox";
      input.name = `${kind}-issue`;
      input.value = value;
      input.dataset.issue = value;
      input.setAttribute("aria-describedby", `${kind}-issues-error`);
      const labelText = document.createElement("span");
      labelText.dataset.issueLabel = value;
      const label = document.createElement("label");
      label.className = "chip";
      label.append(input, labelText);
      return label;
    }));
  }
}

function applyTranslations() {
  document.documentElement.lang = state.lang;
  document.title = `Gato TTS: ${t("pageTitle")}`;
  $("page-title").textContent = t("pageTitle");
  for (const element of document.querySelectorAll("[data-i18n]")) element.textContent = t(element.dataset.i18n);
  for (const element of document.querySelectorAll("[data-i18n-placeholder]")) {
    element.placeholder = t(element.dataset.i18nPlaceholder);
  }
  for (const element of document.querySelectorAll("[data-i18n-aria-label]")) {
    element.setAttribute("aria-label", t(element.dataset.i18nAriaLabel));
  }
  for (const element of document.querySelectorAll("[data-issue-label]")) {
    element.textContent = t(issueLabels[element.dataset.issueLabel]);
  }
  $("custom-audio").setAttribute("aria-label", t("customAudioLabel"));
  const labels = { welcome: t("stepStart"), clips: t("stepListen"), custom: t("stepTry"), closing: t("stepFinish") };
  for (const [step, label] of Object.entries(labels)) {
    const node = document.querySelector(`[data-meter="${step}"] b`);
    if (node) node.textContent = label;
  }
  renderClipTextOnly();
}

function stepForMeter(step) {
  if (step === "context" || step === "welcome") return "welcome";
  if (step === "thanks") return "closing";
  return step;
}

function updateMeter(step) {
  const visual = stepForMeter(step);
  const activeIndex = METER_ORDER.indexOf(visual);
  for (const item of document.querySelectorAll(".soundline li")) {
    const index = METER_ORDER.indexOf(item.dataset.meter);
    const active = index === activeIndex;
    item.classList.toggle("active", active);
    item.classList.toggle("done", index < activeIndex || step === "thanks");
    if (active) item.setAttribute("aria-current", "step");
    else item.removeAttribute("aria-current");
  }
}

function showStep(step) {
  for (const section of document.querySelectorAll(".step")) {
    const active = section.id === `step-${step}`;
    section.hidden = !active;
    section.classList.toggle("active", active);
  }
  updateMeter(step);
  const reduceMotion = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
  window.scrollTo({ top: 0, behavior: reduceMotion ? "auto" : "smooth" });
  if (step === "clips") renderClip();
  if (step === "custom") enterCustomStep();
  if (step === "closing") renderTurnstile();
  const section = document.getElementById(`step-${step}`);
  const heading = section?.querySelector("h2");
  if (section && !section.hidden && heading) {
    heading.tabIndex = -1;
    heading.focus({ preventScroll: true });
  }
  logEvent("step_shown", { step });
}

function clearForm(form) {
  form.reset();
  for (const input of form.querySelectorAll("input[type=checkbox], input[type=radio]")) input.checked = false;
}

function setLocked(element, locked) {
  element.classList.toggle("locked", locked);
  element.inert = locked;
  element.setAttribute("aria-disabled", String(locked));
}

function clipPlayLabel(text) {
  const label = $("clip-play").querySelector("span:last-child");
  if (label) label.textContent = text;
}

function resetClipPlayback() {
  state.clipPlayback = { playCount: 0, completedPlayback: false, startedAt: null };
}

function renderClipTextOnly() {
  const clips = currentClips();
  const clip = clips[state.clipIndex];
  if (!clip) return;
  $("clip-count").textContent = t("clipProgress", { current: state.clipIndex + 1, total: clips.length });
}

function renderClip() {
  const clips = currentClips();
  if (!clips.length) {
    showStep("custom");
    return;
  }
  if (state.clipIndex >= clips.length) {
    showStep("custom");
    return;
  }
  const clip = clips[state.clipIndex];
  resetClipPlayback();
  renderClipTextOnly();
  const audio = $("clip-audio");
  audio.pause();
  audio.src = clip.file;
  audio.load();
  $("clip-transcript").textContent = clip.text;
  const form = $("clip-form");
  clearForm(form);
  setLocked(form, true);
  $("clip-after-understanding").hidden = true;
  $("clip-issues-error").hidden = true;
  setIssueInvalid("clip-issue", false);
  $("clip-unlock").textContent = t("unlockHint");
  clipPlayLabel(t("playClip"));
  logEvent("clip_shown", { clipId: clip.id });
}

function collectIssues(name) {
  return [...document.querySelectorAll(`input[name="${name}"]:checked`)].map((input) => input.value);
}

function responseTime(startedAt) {
  if (startedAt === null) return null;
  return Math.min(30 * 60 * 1000, Math.round(performance.now() - startedAt));
}

function setIssueInvalid(name, invalid) {
  for (const input of document.querySelectorAll(`input[name="${name}"]`)) {
    if (invalid) input.setAttribute("aria-invalid", "true");
    else input.removeAttribute("aria-invalid");
  }
}

function unlockClipForm() {
  setLocked($("clip-form"), false);
  $("clip-unlock").textContent = t("questionsOpen");
  clipPlayLabel(t("replayClip"));
}

function submitClip(event) {
  event.preventDefault();
  const clips = currentClips();
  const clip = clips[state.clipIndex];
  const understood = document.querySelector('input[name="clip-understood"]:checked')?.value;
  if (!understood) {
    alert(t("missingAnswer"));
    return;
  }
  const playback = state.clipPlayback ?? { playCount: 0, completedPlayback: false, startedAt: null };
  const issues = collectIssues("clip-issue");
  if (!issues.length) {
    $("clip-issues-error").hidden = false;
    setIssueInvalid("clip-issue", true);
    document.querySelector('input[name="clip-issue"]')?.focus();
    return;
  }
  $("clip-issues-error").hidden = true;
  setIssueInvalid("clip-issue", false);
  state.fixedAnswers.push({
    clipId: clip.id,
    clipHash: clip.sha256,
    voice: clip.voice,
    understood,
    issues,
    comment: $("clip-comment").value.trim(),
    model: clip.model ?? null,
    playCount: playback.playCount,
    completedPlayback: playback.completedPlayback,
    responseMs: responseTime(playback.startedAt),
  });
  logEvent("clip_answered", { clipId: clip.id, understood });
  state.clipIndex += 1;
  if (state.clipIndex >= clips.length) showStep("custom");
  else renderClip();
}

function wav(data, rate) {
  const header = new DataView(new ArrayBuffer(44));
  const tag = (at, text) => [...text].forEach((char, index) => header.setUint8(at + index, char.charCodeAt(0)));
  tag(0, "RIFF");
  header.setUint32(4, 36 + data.byteLength, true);
  tag(8, "WAVE");
  tag(12, "fmt ");
  header.setUint32(16, 16, true);
  header.setUint16(20, 1, true);
  header.setUint16(22, 1, true);
  header.setUint32(24, rate, true);
  header.setUint32(28, rate * 2, true);
  header.setUint16(32, 2, true);
  header.setUint16(34, 16, true);
  tag(36, "data");
  header.setUint32(40, data.byteLength, true);
  return new Blob([header, data], { type: "audio/wav" });
}

function customVoice() {
  return document.querySelector('input[name="voice"]:checked')?.value ?? "female";
}

function updateSpeedOutput() {
  const value = Number($("speed").value);
  $("speed-value").textContent = `${Number(value.toFixed(2))}×`;
}

function refreshSpeakButton() {
  const info = currentLanguageInfo();
  $("speak-button").disabled = state.busy || !state.ready.has(info?.code);
  $("speak-button").textContent = state.busy ? t("speakingButton") : t("speakButton");
}

function loadCustomVoice() {
  const info = currentLanguageInfo();
  if (!info || !state.worker) return;
  if (!state.ready.has(info.code)) {
    $("custom-loading").hidden = false;
    $("custom-loading-text").textContent = t("loadingVoice");
    $("custom-progress").removeAttribute("value");
    state.worker.postMessage({ type: "load", lang: info });
  } else {
    $("custom-loading").hidden = true;
  }
  refreshSpeakButton();
}

function hideCustomSkip() {
  $("skip-custom").hidden = true;
  $("custom-next-hint").hidden = true;
}

function customFailure(message) {
  state.busy = false;
  state.custom.attempted = true;
  state.custom.succeeded = false;
  hideCustomSkip();
  $("custom-error").textContent = `${t("customFailed")} ${message ?? ""}`.trim();
  $("custom-error").hidden = false;
  $("custom-next").disabled = false;
  refreshSpeakButton();
  logEvent("custom_failed", { message: String(message ?? "").slice(0, 300) });
}

function initWorker() {
  if (state.worker) return;
  state.worker = new Worker("vendor/worker.js", { type: "module" });
  state.worker.onmessage = ({ data }) => {
    const info = currentLanguageInfo();
    const mine = data.code === info?.code;
    if (data.type === "progress" && mine) {
      $("custom-progress").value = data.percent;
      $("custom-loading-text").textContent = `${t("loadingVoice")} ${data.percent}%`;
    } else if (data.type === "ready") {
      state.ready.add(data.code);
      if (mine) $("custom-loading").hidden = true;
      refreshSpeakButton();
      logEvent("custom_voice_ready", { code: data.code });
    } else if (data.type === "failed" && mine) {
      customFailure(data.message);
    } else if (data.type === "result" && data.id === state.request) {
      state.busy = false;
      refreshSpeakButton();
      if (data.error) return customFailure(data.error);
      const samples = data.samples;
      const url = URL.createObjectURL(wav(samples, data.rate));
      const old = $("custom-audio").src;
      if (old) URL.revokeObjectURL(old);
      $("custom-audio").src = url;
      $("custom-info").textContent = t("madeIn", {
        seconds: (samples.length / data.rate).toFixed(1),
        took: data.took.toFixed(2),
      });
      $("custom-result").hidden = false;
      $("custom-error").hidden = true;
      hideCustomSkip();
      state.custom = {
        ...state.custom,
        attempted: true,
        succeeded: true,
        voice: customVoice(),
        speed: Number($("speed").value),
        textLength: $("custom-text").value.length,
        synthesisMs: Math.round(data.took * 1000),
      };
      state.customPlayback = { playCount: 0, completedPlayback: false, startedAt: null };
      setLocked($("custom-feedback"), true);
      $("custom-next").disabled = true;
      logEvent("custom_synthesized", { seconds: Math.round((samples.length / data.rate) * 100) / 100 });
    }
  };
  state.worker.onerror = (event) => customFailure(event.message);
}

function enterCustomStep() {
  const info = currentLanguageInfo();
  if (info && !$("custom-text").value.trim()) $("custom-text").value = info.examples?.[0] ?? "";
  initWorker();
  loadCustomVoice();
}

function submitSpeech(event) {
  event.preventDefault();
  const info = currentLanguageInfo();
  if (!info || state.busy) return;
  state.busy = true;
  state.custom = {
    attempted: true,
    succeeded: false,
    skipped: false,
    voice: customVoice(),
    speed: Number($("speed").value),
    textLength: $("custom-text").value.length,
    model: info.repo || info.revision ? { repo: info.repo ?? null, revision: info.revision ?? null } : null,
  };
  state.customSourceText = $("custom-text").value;
  refreshSpeakButton();
  state.request += 1;
  state.worker.postMessage({
    type: "speak",
    id: state.request,
    lang: info,
    text: $("custom-text").value,
    voice: customVoice(),
    speed: Number($("speed").value),
  });
  logEvent("custom_submitted", { voice: customVoice(), speed: Number($("speed").value), textLength: $("custom-text").value.length });
}

function finishCustom(skip = false) {
  if (skip) {
    state.custom = { attempted: false, skipped: true };
    logEvent("custom_skipped");
    showStep("closing");
    return;
  }
  const playback = state.customPlayback ?? { playCount: 0, completedPlayback: false, startedAt: null };
  const understood = document.querySelector('input[name="custom-understood"]:checked')?.value;
  if (state.custom.succeeded && !understood) {
    $("custom-feedback").reportValidity();
    return;
  }
  const issues = collectIssues("custom-issue");
  if (state.custom.succeeded && !issues.length) {
    $("custom-issues-error").hidden = false;
    setIssueInvalid("custom-issue", true);
    document.querySelector('input[name="custom-issue"]')?.focus();
    return;
  }
  $("custom-issues-error").hidden = true;
  setIssueInvalid("custom-issue", false);
  state.custom = {
    ...state.custom,
    understood,
    issues,
    categories: [...document.querySelectorAll('input[name="custom-category"]:checked')].map((input) => input.value),
    comment: $("custom-comment").value.trim(),
    shareExactText: $("share-text").checked,
    text: $("share-text").checked ? state.customSourceText : null,
    playCount: playback.playCount,
    completedPlayback: playback.completedPlayback,
    responseMs: responseTime(playback.startedAt),
  };
  logEvent("custom_answered", { understood, succeeded: state.custom.succeeded === true });
  showStep("closing");
}

async function renderTurnstile() {
  const siteKey = state.config?.turnstileSiteKey;
  if (!siteKey || state.turnstileWidget !== null) return;
  if (!window.turnstile) {
    await new Promise((resolve, reject) => {
      const script = document.createElement("script");
      script.src = "https://challenges.cloudflare.com/turnstile/v0/api.js?render=explicit";
      script.async = true;
      script.defer = true;
      script.onload = resolve;
      script.onerror = reject;
      document.head.append(script);
    }).catch(() => {});
  }
  if (window.turnstile) {
    state.turnstileWidget = window.turnstile.render("#turnstile-widget", { sitekey: siteKey });
  }
}

async function submitFeedback(event) {
  event.preventDefault();
  $("submit-error").hidden = true;
  const wantsPanel = $("wants-panel").checked;
  const emailInput = $("email");
  const email = emailInput.value.trim();
  emailInput.removeAttribute("aria-invalid");
  if (wantsPanel && !email) {
    emailInput.setAttribute("aria-invalid", "true");
    $("submit-error").textContent = t("emailRequiredForPanel");
    $("submit-error").hidden = false;
    emailInput.focus();
    return;
  }
  const button = $("submit-button");
  button.disabled = true;
  button.textContent = t("submittingButton");
  const payload = {
    sessionId: state.sessionId,
    lang: state.lang,
    flowVersion: state.config.flowVersion,
    context: state.context,
    fixed: state.fixedAnswers,
    custom: state.custom,
    closing: {
      lastUse: $("last-use").value,
      lastUseDetail: $("last-use-detail").value.trim(),
      lastTool: $("last-tool").value.trim(),
      wantsPanel,
      email,
    },
    events: state.events,
    turnstileToken: state.turnstileWidget !== null && window.turnstile ? window.turnstile.getResponse(state.turnstileWidget) : null,
  };
  try {
    const response = await fetch("/api/feedback", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    const result = await response.json().catch(() => ({}));
    if (!response.ok || !result.ok) throw new Error(result.error ?? `HTTP ${response.status}`);
    logEvent("feedback_submitted");
    showStep("thanks");
  } catch (error) {
    $("submit-error").textContent = `${t("errorGeneric")} ${error.message ?? error}`;
    $("submit-error").hidden = false;
    button.disabled = false;
    button.textContent = t("submitButton");
  }
}

function setupIssueExclusivity() {
  document.addEventListener("change", (event) => {
    const input = event.target;
    if (!(input instanceof HTMLInputElement) || !input.dataset.issue || !input.checked) return;
    const name = input.name;
    if (input.value === "nothing") {
      for (const other of document.querySelectorAll(`input[name="${name}"]`)) {
        if (other !== input) other.checked = false;
      }
    } else {
      const nothing = document.querySelector(`input[name="${name}"][value="nothing"]`);
      if (nothing) nothing.checked = false;
    }
  });
}

function setupForms() {
  $("welcome-form").addEventListener("submit", (event) => {
    event.preventDefault();
    state.lang = $("language-select").value;
    applyTranslations();
    logEvent("language_selected", { lang: state.lang });
    showStep("context");
  });

  $("context-form").addEventListener("submit", (event) => {
    event.preventDefault();
    state.context = {
      speakerStatus: document.querySelector('input[name="speaker"]:checked')?.value ?? null,
      playbackDevice: document.querySelector('input[name="device"]:checked')?.value ?? null,
      ttsUse: $("tts-use").value.trim(),
    };
    logEvent("context_answered", state.context);
    showStep(currentClips().length ? "clips" : "custom");
  });

  for (const back of document.querySelectorAll("[data-back]")) {
    back.addEventListener("click", () => showStep(back.dataset.back));
  }

  $("clip-play").addEventListener("click", () => $("clip-audio").play().catch(() => {}));
  $("clip-audio").addEventListener("play", () => {
    if (!state.clipPlayback) resetClipPlayback();
    state.clipPlayback.playCount += 1;
    if (state.clipPlayback.startedAt === null) state.clipPlayback.startedAt = performance.now();
    unlockClipForm();
    logEvent("clip_played", { count: state.clipPlayback.playCount });
  });
  $("clip-audio").addEventListener("ended", () => {
    if (state.clipPlayback) state.clipPlayback.completedPlayback = true;
    logEvent("clip_completed");
  });
  document.addEventListener("change", (event) => {
    if (event.target instanceof HTMLInputElement && event.target.name === "clip-understood") {
      $("clip-after-understanding").hidden = false;
    }
    if (event.target instanceof HTMLInputElement && event.target.name === "custom-understood") {
      $("custom-next").disabled = false;
    }
    if (event.target instanceof HTMLInputElement && event.target.name === "clip-issue") {
      $("clip-issues-error").hidden = true;
      setIssueInvalid("clip-issue", false);
    }
    if (event.target instanceof HTMLInputElement && event.target.name === "custom-issue") {
      $("custom-issues-error").hidden = true;
      setIssueInvalid("custom-issue", false);
    }
  });
  $("clip-form").addEventListener("submit", submitClip);

  $("speed").addEventListener("input", updateSpeedOutput);
  updateSpeedOutput();
  $("speak-form").addEventListener("submit", submitSpeech);
  $("custom-audio").addEventListener("play", () => {
    if (!state.customPlayback) state.customPlayback = { playCount: 0, completedPlayback: false, startedAt: null };
    state.customPlayback.playCount += 1;
    if (state.customPlayback.startedAt === null) state.customPlayback.startedAt = performance.now();
    setLocked($("custom-feedback"), false);
    logEvent("custom_played", { count: state.customPlayback.playCount });
  });
  $("custom-audio").addEventListener("ended", () => {
    if (state.customPlayback) state.customPlayback.completedPlayback = true;
  });
  $("skip-custom").addEventListener("click", () => finishCustom(true));
  $("custom-next").addEventListener("click", () => finishCustom(false));
  $("closing-form").addEventListener("submit", submitFeedback);
}

function chooseInitialLanguage() {
  const params = new URLSearchParams(location.search);
  const pathLanguage = location.pathname.split("/").filter(Boolean)[0];
  const wanted = params.get("lang") ?? (state.demoLanguages.some((lang) => lang.code === pathLanguage) ? pathLanguage : null);
  if (wanted && state.demoLanguages.some((lang) => lang.code === wanted)) return wanted;
  const browser = navigator.language.slice(0, 2).toLowerCase();
  if (state.demoLanguages.some((lang) => lang.code === browser)) return browser;
  return state.demoLanguages[0]?.code ?? "en";
}

async function init() {
  buildIssueInputs();
  setupIssueExclusivity();
  setupForms();
  const [config, clipManifest, demoLanguages] = await Promise.all([
    getJson("feedback-config.json"),
    getJson("clips/manifest.json", true),
    getJson("vendor/languages.json"),
  ]);
  state.config = config;
  state.clipManifest = clipManifest ?? { languages: [] };
  const clipLanguages = new Set(
    (state.clipManifest.languages ?? []).filter((group) => group.clips?.length).map((group) => group.lang),
  );
  const localizedLanguages = demoLanguages.filter((lang) => translations[lang.code]);
  const feedbackLanguages = localizedLanguages.filter((lang) => clipLanguages.has(lang.code));
  state.demoLanguages = feedbackLanguages.length ? feedbackLanguages : localizedLanguages;
  const select = $("language-select");
  select.replaceChildren(...state.demoLanguages.map((lang) => new Option(LANGUAGE_NAMES[lang.code] ?? lang.name, lang.code)));
  state.lang = chooseInitialLanguage();
  select.value = state.lang;
  applyTranslations();
  logEvent("session_started", { lang: state.lang });
}

init().catch((error) => {
  $("load-error").textContent = `${translations.en.loadError} ${error.message ?? error}`;
  $("load-error").hidden = false;
});
