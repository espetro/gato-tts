import test from "node:test";
import assert from "node:assert/strict";
import { validateProgress } from "../src/progress.mjs";

function validDraft() {
  return {
    lang: "ca",
    sessionId: "550e8400-e29b-41d4-a716-446655440000",
    step: "listen",
    clipIndex: 1,
    state: { input: { context: { speakerStatus: "native" } }, events: [] },
  };
}

test("accepts a valid progress draft", () => {
  const result = validateProgress(validDraft());
  assert.equal(result.ok, true);
  assert.equal(result.value.lang, "ca");
  assert.equal(result.value.step, "listen");
});

test("rejects bad language and session id", () => {
  const payload = validDraft();
  payload.lang = "catalan!!";
  payload.sessionId = "x";
  const result = validateProgress(payload);
  assert.equal(result.ok, false);
  assert.ok(result.errors.some((error) => error.path === "lang"));
  assert.ok(result.errors.some((error) => error.path === "sessionId"));
});

test("rejects oversized or non-object state", () => {
  const payload = validDraft();
  payload.state = "nope";
  assert.equal(validateProgress(payload).ok, false);
  payload.state = { blob: "x".repeat(400 * 1024) };
  assert.equal(validateProgress(payload).ok, false);
});

test("defaults unknown step and clamps clip index", () => {
  const payload = validDraft();
  payload.step = "sideways";
  payload.clipIndex = -4;
  const result = validateProgress(payload);
  assert.equal(result.ok, true);
  assert.equal(result.value.step, "start");
  assert.equal(result.value.clipIndex, 0);
});
