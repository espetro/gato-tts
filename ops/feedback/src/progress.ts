const LANG = /^[a-z]{2,3}$/;
const SESSION = /^[A-Za-z0-9][A-Za-z0-9_-]{7,79}$/;
const STEPS = new Set(["start", "listen", "try", "finish"]);
const MAX_STATE_BYTES = 384 * 1024;

type Issue = { path: string; message: string };

const fail = (errors: Issue[], path: string, message: string) => errors.push({ path, message });

export function validateProgress(input: unknown) {
  const errors: Issue[] = [];
  if (!input || typeof input !== "object" || Array.isArray(input)) {
    return { ok: false, errors: [{ path: "$", message: "must be an object" }] };
  }
  const body = input as Record<string, any>;
  const lang = typeof body.lang === "string" && LANG.test(body.lang) ? body.lang : null;
  if (!lang) fail(errors, "lang", "invalid language");
  const sessionId =
    typeof body.sessionId === "string" && SESSION.test(body.sessionId) ? body.sessionId : null;
  if (!sessionId) fail(errors, "sessionId", "invalid session id");
  const step = typeof body.step === "string" && STEPS.has(body.step) ? body.step : "start";
  const clipIndex =
    Number.isInteger(body.clipIndex) && body.clipIndex >= 0 && body.clipIndex <= 20
      ? body.clipIndex
      : 0;
  if (body.state === undefined || body.state === null || typeof body.state !== "object" || Array.isArray(body.state)) {
    fail(errors, "state", "must be an object");
  } else {
    let encoded: string | undefined;
    try {
      encoded = JSON.stringify(body.state);
    } catch {
      fail(errors, "state", "must be JSON serializable");
    }
    if (encoded !== undefined && encoded.length > MAX_STATE_BYTES) {
      fail(errors, "state", "must be at most 384KB when encoded");
    }
  }
  return errors.length
    ? { ok: false, errors }
    : { ok: true, value: { lang, sessionId, step, clipIndex, state: body.state } };
}
