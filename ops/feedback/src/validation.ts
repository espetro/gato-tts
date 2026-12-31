const UNDERSTOOD = new Set(["yes", "partly", "no"]);
const ISSUES = new Set([
  "robotic-flat",
  "wrong-pronunciation",
  "unnatural-pauses",
  "wrong-rhythm-speed",
  "skipped-repeated-words",
  "noise-artifacts",
  "nothing",
]);
const CATEGORIES = new Set(["ordinary-words", "numbers", "names-foreign-words", "punctuation"]);
const SPEAKER = new Set(["native", "fluent", "learner"]);
const DEVICES = new Set(["headphones", "phone-speaker", "computer-speaker"]);
const LAST_USE = new Set(["today", "this-week", "this-month", "longer-ago", "never", "prefer-not-to-say"]);
const MAX_EVENT_AT = Date.UTC(2100, 0, 1);

type Issue = { path: string; message: string };

const fail = (errors: Issue[], path: string, message: string) => {
  errors.push({ path, message });
};

const string = (
  value: unknown,
  path: string,
  errors: Issue[],
  { max = 1000, required = false, pattern = null as RegExp | null } = {},
) => {
  if (value === undefined || value === null || value === "") {
    if (required) fail(errors, path, "required");
    return null;
  }
  if (typeof value !== "string") {
    fail(errors, path, "must be a string");
    return null;
  }
  const trimmed = value.trim();
  if (required && !trimmed) {
    fail(errors, path, "required");
    return null;
  }
  if (trimmed.length > max) {
    fail(errors, path, `must be at most ${max} characters`);
    return null;
  }
  if (pattern && trimmed && !pattern.test(trimmed)) {
    fail(errors, path, "has an invalid format");
    return null;
  }
  return trimmed || null;
};

const bool = (value: unknown, path: string, errors: Issue[], fallback = false) => {
  if (value === undefined || value === null) return fallback;
  if (typeof value !== "boolean") {
    fail(errors, path, "must be true or false");
    return fallback;
  }
  return value;
};

const integer = (
  value: unknown,
  path: string,
  errors: Issue[],
  { min = 0, max = Number.MAX_SAFE_INTEGER, required = false } = {},
) => {
  if (value === undefined || value === null) {
    if (required) fail(errors, path, "required");
    return null;
  }
  if (typeof value !== "number" || !Number.isInteger(value) || value < min || value > max) {
    fail(errors, path, `must be an integer between ${min} and ${max}`);
    return null;
  }
  return value;
};

const number = (
  value: unknown,
  path: string,
  errors: Issue[],
  { min, max, required = false }: { min: number; max: number; required?: boolean },
) => {
  if (value === undefined || value === null) {
    if (required) fail(errors, path, "required");
    return null;
  }
  if (typeof value !== "number" || !Number.isFinite(value) || value < min || value > max) {
    fail(errors, path, `must be a number between ${min} and ${max}`);
    return null;
  }
  return value;
};

const choice = (
  value: unknown,
  allowed: Set<string>,
  path: string,
  errors: Issue[],
  { required = false } = {},
) => {
  if (value === undefined || value === null || value === "") {
    if (required) fail(errors, path, "required");
    return null;
  }
  if (typeof value !== "string" || !allowed.has(value)) {
    fail(errors, path, "is not an allowed choice");
    return null;
  }
  return value;
};

const stringList = (
  value: unknown,
  allowed: Set<string>,
  path: string,
  errors: Issue[],
  { maxItems = 12 } = {},
) => {
  if (value === undefined || value === null) return [];
  if (!Array.isArray(value) || value.length > maxItems) {
    fail(errors, path, `must be a list of at most ${maxItems} choices`);
    return [];
  }
  const out: string[] = [];
  for (const [index, item] of value.entries()) {
    if (typeof item !== "string" || !allowed.has(item)) {
      fail(errors, `${path}[${index}]`, "is not an allowed choice");
    } else if (!out.includes(item)) {
      out.push(item);
    }
  }
  return out;
};

const playback = (value: any, prefix: string, errors: Issue[]) => ({
  playCount: integer(value?.playCount, `${prefix}.playCount`, errors, { min: 0, max: 100 }) ?? 0,
  completedPlayback: bool(value?.completedPlayback, `${prefix}.completedPlayback`, errors, false),
  responseMs: integer(value?.responseMs, `${prefix}.responseMs`, errors, { min: 0, max: 30 * 60 * 1000 }),
});

const model = (value: any, prefix: string, errors: Issue[]) => {
  if (value === undefined || value === null) return null;
  if (typeof value !== "object" || Array.isArray(value)) {
    fail(errors, prefix, "must be an object");
    return null;
  }
  const repo = string(value.repo, `${prefix}.repo`, errors, { max: 200 });
  const revision = string(value.revision, `${prefix}.revision`, errors, { max: 120 });
  return repo || revision ? { repo, revision } : null;
};

export function validateSubmission(input: unknown) {
  const errors: Issue[] = [];
  if (!input || typeof input !== "object" || Array.isArray(input)) {
    return { ok: false, errors: [{ path: "$", message: "must be an object" }] };
  }
  const body = input as Record<string, any>;

  const sessionId = string(body.sessionId, "sessionId", errors, {
    required: true,
    max: 80,
    pattern: /^[A-Za-z0-9][A-Za-z0-9_-]{7,79}$/,
  });
  const lang = string(body.lang, "lang", errors, {
    required: true,
    max: 3,
    pattern: /^[a-z]{2,3}$/,
  });
  const flowVersion = string(body.flowVersion, "flowVersion", errors, { required: true, max: 80 });
  const turnstileToken = string(body.turnstileToken, "turnstileToken", errors, { max: 4096 });

  const contextInput = body.context && typeof body.context === "object" ? body.context : {};
  const context = {
    speakerStatus: choice(contextInput.speakerStatus, SPEAKER, "context.speakerStatus", errors),
    playbackDevice: choice(contextInput.playbackDevice, DEVICES, "context.playbackDevice", errors),
    ttsUse: string(contextInput.ttsUse, "context.ttsUse", errors, { max: 300 }),
  };

  const fixedInput = body.fixed === undefined ? [] : body.fixed;
  const fixed: Record<string, unknown>[] = [];
  if (!Array.isArray(fixedInput) || fixedInput.length > 10) {
    fail(errors, "fixed", "must be a list of at most 10 clip answers");
  } else {
    fixedInput.forEach((item, index) => {
      const prefix = `fixed[${index}]`;
      if (!item || typeof item !== "object" || Array.isArray(item)) {
        fail(errors, prefix, "must be an object");
        return;
      }
      const issues = stringList(item.issues, ISSUES, `${prefix}.issues`, errors);
      if (!issues.length) fail(errors, `${prefix}.issues`, "at least one issue choice is required");
      fixed.push({
        clipId: string(item.clipId, `${prefix}.clipId`, errors, {
          required: true,
          max: 100,
          pattern: /^[A-Za-z0-9][A-Za-z0-9_.-]{0,99}$/,
        }),
        clipHash: string(item.clipHash, `${prefix}.clipHash`, errors, { max: 128, pattern: /^[a-f0-9]{0,128}$/ }),
        voice: string(item.voice, `${prefix}.voice`, errors, { max: 40 }),
        understood: choice(item.understood, UNDERSTOOD, `${prefix}.understood`, errors, { required: true }),
        issues,
        comment: string(item.comment, `${prefix}.comment`, errors, { max: 1000 }),
        model: model(item.model, `${prefix}.model`, errors),
        ...playback(item, prefix, errors),
      });
    });
  }

  const customInput = body.custom && typeof body.custom === "object" ? body.custom : {};
  const attempted = bool(customInput.attempted, "custom.attempted", errors, false);
  const shareExactText = bool(customInput.shareExactText, "custom.shareExactText", errors, false);
  const customText = string(customInput.text, "custom.text", errors, { max: 500 });
  const customIssues = stringList(customInput.issues, ISSUES, "custom.issues", errors);
  const custom = {
    attempted,
    succeeded: bool(customInput.succeeded, "custom.succeeded", errors, false),
    skipped: bool(customInput.skipped, "custom.skipped", errors, false),
    voice: string(customInput.voice, "custom.voice", errors, { max: 40 }),
    speed: number(customInput.speed, "custom.speed", errors, { min: 0.5, max: 2 }),
    textLength: integer(customInput.textLength, "custom.textLength", errors, { min: 0, max: 500 }),
    categories: stringList(customInput.categories, CATEGORIES, "custom.categories", errors),
    understood: choice(customInput.understood, UNDERSTOOD, "custom.understood", errors),
    issues: customIssues,
    comment: string(customInput.comment, "custom.comment", errors, { max: 1000 }),
    shareExactText,
    text: shareExactText ? customText : null,
    synthesisMs: integer(customInput.synthesisMs, "custom.synthesisMs", errors, { min: 0, max: 10 * 60 * 1000 }),
    model: model(customInput.model, "custom.model", errors),
    ...playback(customInput, "custom", errors),
  };
  if (attempted && custom.succeeded && !custom.understood) {
    fail(errors, "custom.understood", "required when custom synthesis succeeded");
  }
  if (attempted && custom.succeeded && !customIssues.length) {
    fail(errors, "custom.issues", "at least one issue choice is required when custom synthesis succeeded");
  }

  const closingInput = body.closing && typeof body.closing === "object" ? body.closing : {};
  const email = string(closingInput.email, "closing.email", errors, {
    max: 254,
    pattern: /^[^\s@]+@[^\s@]+\.[^\s@]+$/,
  });
  const closing = {
    lastUse: choice(closingInput.lastUse, LAST_USE, "closing.lastUse", errors),
    lastUseDetail: string(closingInput.lastUseDetail, "closing.lastUseDetail", errors, { max: 500 }),
    lastTool: string(closingInput.lastTool, "closing.lastTool", errors, { max: 200 }),
    wantsPanel: bool(closingInput.wantsPanel, "closing.wantsPanel", errors, false),
    email,
  };
  if (closing.wantsPanel && !email) fail(errors, "closing.email", "required when joining the listener panel");

  const eventsInput = body.events === undefined ? [] : body.events;
  const events: { type: string; at: number; payloadJson: string }[] = [];
  if (!Array.isArray(eventsInput) || eventsInput.length > 100) {
    fail(errors, "events", "must be a list of at most 100 events");
  } else {
    eventsInput.forEach((event, index) => {
      const prefix = `events[${index}]`;
      if (!event || typeof event !== "object" || Array.isArray(event)) {
        fail(errors, prefix, "must be an object");
        return;
      }
      const type = string(event.type, `${prefix}.type`, errors, {
        required: true,
        max: 60,
        pattern: /^[A-Za-z0-9][A-Za-z0-9_.-]{1,59}$/,
      });
      const at = integer(event.at, `${prefix}.at`, errors, { min: 0, max: MAX_EVENT_AT, required: true });
      let payloadJson: string | null = "{}";
      if (event.payload !== undefined) {
        try {
          payloadJson = JSON.stringify(event.payload);
        } catch {
          fail(errors, `${prefix}.payload`, "must be JSON serializable");
          payloadJson = null;
        }
        if (payloadJson && payloadJson.length > 2000) {
          fail(errors, `${prefix}.payload`, "must be at most 2000 characters when encoded");
          payloadJson = null;
        }
      }
      if (type && at !== null && payloadJson) events.push({ type, at, payloadJson });
    });
  }

  if (!fixed.length && !attempted) {
    fail(errors, "fixed", "at least one fixed clip answer or a custom-text attempt is required");
  }

  return errors.length
    ? { ok: false, errors }
    : {
        ok: true,
        value: {
          sessionId,
          lang,
          flowVersion,
          turnstileToken,
          context,
          fixed,
          custom,
          closing,
          events,
        },
      };
}
