const LANG = /^[a-z]{2,3}$/;
const SESSION = /^[A-Za-z0-9][A-Za-z0-9_-]{7,79}$/;
const STEPS = new Set(["start", "listen", "try", "finish"]);
const MAX_STATE_BYTES = 384 * 1024;

const fail = (errors, path, message) => errors.push({ path, message });

export function validateProgress(input) {
  const errors = [];
  if (!input || typeof input !== "object" || Array.isArray(input)) {
    return { ok: false, errors: [{ path: "$", message: "must be an object" }] };
  }
  const lang = typeof input.lang === "string" && LANG.test(input.lang) ? input.lang : null;
  if (!lang) fail(errors, "lang", "invalid language");
  const sessionId =
    typeof input.sessionId === "string" && SESSION.test(input.sessionId) ? input.sessionId : null;
  if (!sessionId) fail(errors, "sessionId", "invalid session id");
  const step = typeof input.step === "string" && STEPS.has(input.step) ? input.step : "start";
  const clipIndex =
    Number.isInteger(input.clipIndex) && input.clipIndex >= 0 && input.clipIndex <= 20
      ? input.clipIndex
      : 0;
  if (input.state === undefined || input.state === null || typeof input.state !== "object" || Array.isArray(input.state)) {
    fail(errors, "state", "must be an object");
  } else {
    let encoded;
    try {
      encoded = JSON.stringify(input.state);
    } catch {
      fail(errors, "state", "must be JSON serializable");
    }
    if (encoded !== undefined && encoded.length > MAX_STATE_BYTES) {
      fail(errors, "state", "must be at most 384KB when encoded");
    }
  }
  return errors.length
    ? { ok: false, errors }
    : { ok: true, value: { lang, sessionId, step, clipIndex, state: input.state } };
}
