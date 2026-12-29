import test from "node:test";
import assert from "node:assert/strict";
import { validateSubmission } from "../src/validation.mjs";

function validPayload() {
  return {
    sessionId: "550e8400-e29b-41d4-a716-446655440000",
    lang: "ca",
    flowVersion: "2026-12-29-feedback-v1",
    context: {
      speakerStatus: "native",
      playbackDevice: "headphones",
      ttsUse: "reading articles",
    },
    fixed: [
      {
        clipId: "ca-plain-01",
        clipHash: "374efa07073b8ef0e7ce8f8a2db68e11e9a3588b7b83447840f3f363cad9aab2",
        voice: "female",
        understood: "yes",
        issues: ["nothing"],
        comment: "",
        playCount: 1,
        completedPlayback: true,
        responseMs: 12000,
        model: { repo: "espetro/gato-tts-ca", revision: "84de361a1e9e5441248a63698032c01813208530" },
      },
    ],
    custom: {
      attempted: true,
      succeeded: true,
      voice: "female",
      speed: 1,
      textLength: 24,
      categories: ["ordinary-words"],
      understood: "partly",
      issues: ["robotic-flat"],
      comment: "flat ending",
      shareExactText: false,
      text: "secret text that must not be stored",
      synthesisMs: 1800,
      model: { repo: "espetro/gato-tts-ca", revision: "84de361a1e9e5441248a63698032c01813208530" },
      playCount: 2,
      completedPlayback: true,
      responseMs: 15000,
    },
    closing: {
      lastUse: "this-month",
      lastUseDetail: "video voiceover",
      lastTool: "system voice",
      wantsPanel: false,
      email: "",
    },
    events: [{ type: "session_started", at: Date.now(), payload: { lang: "ca" } }],
  };
}

test("accepts a valid submission and normalizes private custom text away", () => {
  const result = validateSubmission(validPayload());
  assert.equal(result.ok, true, JSON.stringify(result.errors));
  assert.equal(result.value.custom.text, null);
  assert.equal(result.value.fixed[0].clipId, "ca-plain-01");
  assert.equal(result.value.custom.model.revision, "84de361a1e9e5441248a63698032c01813208530");
});

test("keeps exact custom text only when consent is explicit", () => {
  const payload = validPayload();
  payload.custom.shareExactText = true;
  const result = validateSubmission(payload);
  assert.equal(result.ok, true, JSON.stringify(result.errors));
  assert.equal(result.value.custom.text, "secret text that must not be stored");
});

test("rejects unknown issue tags", () => {
  const payload = validPayload();
  payload.fixed[0].issues = ["sounds-bad"];
  const result = validateSubmission(payload);
  assert.equal(result.ok, false);
  assert.ok(result.errors.some((error) => error.path === "fixed[0].issues[0]"));
});

test("requires explicit issue choices for listened audio", () => {
  const payload = validPayload();
  payload.fixed[0].issues = [];
  payload.custom.issues = [];
  const result = validateSubmission(payload);
  assert.equal(result.ok, false);
  assert.ok(result.errors.some((error) => error.path === "fixed[0].issues"));
  assert.ok(result.errors.some((error) => error.path === "custom.issues"));
});

test("rejects an empty feedback submission", () => {
  const payload = validPayload();
  payload.fixed = [];
  payload.custom = { attempted: false };
  const result = validateSubmission(payload);
  assert.equal(result.ok, false);
  assert.ok(result.errors.some((error) => error.path === "fixed"));
});

test("rejects malformed email and oversized comments", () => {
  const payload = validPayload();
  payload.closing.email = "not-an-email";
  payload.fixed[0].comment = "x".repeat(1001);
  const result = validateSubmission(payload);
  assert.equal(result.ok, false);
  assert.ok(result.errors.some((error) => error.path === "closing.email"));
  assert.ok(result.errors.some((error) => error.path === "fixed[0].comment"));
});

test("requires an email when someone joins the listener panel", () => {
  const payload = validPayload();
  payload.closing.wantsPanel = true;
  payload.closing.email = "";
  const result = validateSubmission(payload);
  assert.equal(result.ok, false);
  assert.ok(result.errors.some((error) => error.path === "closing.email"));
});
