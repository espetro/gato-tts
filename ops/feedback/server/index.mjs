// Node runtime for the listener-feedback app, used for self-hosted deploys
// (e.g. the OVH VPS). It mirrors src/index.ts: same validation modules, same
// endpoints, same cookie/dedupe semantics, over node:sqlite instead of D1.
//
// Env: PORT (default 3010), HOST (default 0.0.0.0), DB_PATH (required),
// TURNSTILE_BYPASS=true to skip Turnstile when no secret is configured,
// ADMIN_TOKEN for /api/export.

import { createServer } from "node:http";
import { readFile } from "node:fs/promises";
import { existsSync, statSync } from "node:fs";
import { extname, join, normalize } from "node:path";
import { fileURLToPath } from "node:url";
import { DatabaseSync } from "node:sqlite";
import { validateProgress } from "../src/progress.mjs";
import { validateSubmission } from "../src/validation.mjs";

const ROOT = fileURLToPath(new URL("..", import.meta.url));
const PUBLIC_DIR = join(ROOT, "public");
const PORT = Number(process.env.PORT ?? 3010);
const HOST = process.env.HOST ?? "0.0.0.0";
const DB_PATH = process.env.DB_PATH;
const ADMIN_TOKEN = process.env.ADMIN_TOKEN ?? "";
const TURNSTILE_BYPASS = process.env.TURNSTILE_BYPASS === "true";
const TURNSTILE_SECRET = process.env.TURNSTILE_SECRET ?? "";
const TURNSTILE_SITE_KEY = process.env.TURNSTILE_SITE_KEY ?? "";

if (!DB_PATH) {
  console.error("DB_PATH is required");
  process.exit(1);
}

const db = new DatabaseSync(DB_PATH);
db.exec("PRAGMA journal_mode = WAL");
db.exec("PRAGMA foreign_keys = ON");

const MIME = {
  ".html": "text/html; charset=utf-8",
  ".js": "text/javascript; charset=utf-8",
  ".mjs": "text/javascript; charset=utf-8",
  ".css": "text/css; charset=utf-8",
  ".json": "application/json; charset=utf-8",
  ".wav": "audio/wav",
  ".woff2": "font/woff2",
  ".py": "text/x-python; charset=utf-8",
  ".txt": "text/plain; charset=utf-8",
  ".map": "application/json",
};

const JSON_HEADERS = { "Content-Type": "application/json; charset=utf-8", "Cache-Control": "no-store" };
const COOKIE = "respondent_id";
const COOKIE_MAX_AGE = 60 * 60 * 24 * 365;

function json(res, data, status = 200, extra = {}) {
  const body = JSON.stringify(data);
  res.writeHead(status, { ...JSON_HEADERS, ...extra });
  res.end(body);
}

function securityHeaders(res) {
  res.setHeader("X-Content-Type-Options", "nosniff");
  res.setHeader("X-Frame-Options", "DENY");
  res.setHeader("Referrer-Policy", "no-referrer");
  res.setHeader("Permissions-Policy", "camera=(), microphone=(), geolocation=()");
}

function readBody(req, maxBytes = 64 * 1024) {
  return new Promise((resolve, reject) => {
    const chunks = [];
    let size = 0;
    req.on("data", (chunk) => {
      size += chunk.length;
      if (size > maxBytes) {
        reject(new Error("too_large"));
        req.destroy();
        return;
      }
      chunks.push(chunk);
    });
    req.on("end", () => resolve(Buffer.concat(chunks).toString("utf8")));
    req.on("error", reject);
  });
}

async function readJson(req, maxBytes) {
  try {
    const text = await readBody(req, maxBytes);
    if (!text) return null;
    return JSON.parse(text);
  } catch {
    return null;
  }
}

function respondentFrom(req) {
  const header = req.headers.cookie ?? "";
  for (const part of header.split(";")) {
    const [name, ...rest] = part.trim().split("=");
    if (name === COOKIE) {
      const value = rest.join("=").trim();
      if (/^[A-Za-z0-9-]{8,80}$/.test(value)) return value;
    }
  }
  return null;
}

function setRespondentCookie(req, res, id) {
  const secure = req.socket.encrypted ? "; Secure" : "";
  res.setHeader(
    "Set-Cookie",
    `${COOKIE}=${id}; Path=/; HttpOnly; SameSite=Lax; Max-Age=${COOKIE_MAX_AGE}${secure}`
  );
}

async function verifyTurnstile(req, token) {
  if (!TURNSTILE_SECRET) {
    const host = req.headers.host ?? "";
    const local =
      host.startsWith("127.0.0.1") ||
      host.startsWith("localhost") ||
      host.startsWith("[::1]") ||
      host.endsWith(".localhost") ||
      host.startsWith("100.") ||
      TURNSTILE_BYPASS;
    return local;
  }
  if (!token) return false;
  const ip = req.headers["x-forwarded-for"]?.split(",")[0]?.trim() ?? req.socket.remoteAddress ?? "";
  const body = new URLSearchParams({
    secret: TURNSTILE_SECRET,
    response: token,
    remoteip: ip,
  });
  try {
    const response = await fetch("https://challenges.cloudflare.com/turnstile/v0/siteverify", {
      method: "POST",
      headers: { "Content-Type": "application/x-www-form-urlencoded" },
      body,
    });
    if (!response.ok) return false;
    const result = await response.json();
    return result.success === true;
  } catch {
    return false;
  }
}

const q = {
  draftGet: db.prepare(
    "SELECT * FROM feedback_drafts WHERE respondent_id = ? AND lang = ? LIMIT 1"
  ),
  draftInsert: db.prepare(
    `INSERT INTO feedback_drafts
      (id, respondent_id, lang, session_id, step, clip_index, state_json, created_at, updated_at)
     VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)`
  ),
  draftUpdate: db.prepare(
    `UPDATE feedback_drafts
     SET session_id = ?, step = ?, clip_index = ?, state_json = ?, updated_at = ?
     WHERE id = ?`
  ),
  draftMarkSubmitted: db.prepare(
    "UPDATE feedback_drafts SET submitted_at = ?, updated_at = ? WHERE respondent_id = ? AND lang = ?"
  ),
  sessionById: db.prepare("SELECT id FROM feedback_sessions WHERE id = ? LIMIT 1"),
  sessionByRespondent: db.prepare(
    "SELECT id FROM feedback_sessions WHERE respondent_id = ? AND lang = ? AND completed = 1 LIMIT 1"
  ),
  sessionInsert: db.prepare(
    `INSERT INTO feedback_sessions
      (id, created_at, updated_at, respondent_id, lang, flow_version, speaker_status,
       playback_device, tts_use, last_use, last_use_detail, last_tool, contact_email,
       wants_panel, completed, user_agent)
     VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 1, ?)`
  ),
  itemInsert: db.prepare(
    `INSERT INTO feedback_items
      (session_id, created_at, kind, ordinal, clip_id, clip_hash, voice, understood,
       issues_json, comment, play_count, completed_playback, response_ms, speed,
       text_length, categories_json, custom_text, model_json, synthesis_ms, attempted, succeeded)
     VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)`
  ),
  eventInsert: db.prepare(
    "INSERT INTO feedback_events (session_id, created_at, type, at, payload_json) VALUES (?, ?, ?, ?, ?)"
  ),
  stats: db.prepare(
    "SELECT lang, COUNT(*) AS count FROM feedback_sessions WHERE completed = 1 GROUP BY lang"
  ),
  exportSessions: db.prepare("SELECT * FROM feedback_sessions LIMIT 1000"),
  exportItems: db.prepare("SELECT * FROM feedback_items LIMIT 5000"),
  exportEvents: db.prepare("SELECT * FROM feedback_events LIMIT 10000"),
  exportDrafts: db.prepare("SELECT * FROM feedback_drafts LIMIT 2000"),
};

function clipItem(sessionId, row, ordinal, now) {
  return [
    sessionId, now, "fixed_clip", ordinal, row.clipId, row.clipHash, row.voice,
    row.understood, JSON.stringify(row.issues), row.comment, row.playCount,
    row.completedPlayback ? 1 : 0, row.responseMs, null, null, "[]",
    null, row.model ? JSON.stringify(row.model) : null, null, null, null,
  ];
}

function customItem(sessionId, row, now) {
  return [
    sessionId, now, "custom_text", 0, null, null, row.voice, row.understood,
    JSON.stringify(row.issues), row.comment, row.playCount,
    row.completedPlayback ? 1 : 0, row.responseMs, row.speed, row.textLength,
    JSON.stringify(row.categories), row.text, row.model ? JSON.stringify(row.model) : null,
    row.synthesisMs, row.attempted ? 1 : 0, row.succeeded ? 1 : 0,
  ];
}

function handleProgress(req, res, url, respondentId, isNew) {
  const done = () => {
    if (isNew) setRespondentCookie(req, res, respondentId);
  };
  if (req.method === "GET") {
    const lang = url.searchParams.get("lang") ?? "";
    if (!/^[a-z]{2,3}$/.test(lang)) return json(res, { ok: false, error: "invalid_lang" }, 400);
    const draft = q.draftGet.get(respondentId, lang);
    const session = q.sessionByRespondent.get(respondentId, lang);
    const completed = Boolean(session) || Boolean(draft?.submitted_at);
    let state = null;
    if (draft?.state_json) {
      try {
        state = JSON.parse(draft.state_json);
      } catch {
        state = null;
      }
    }
    done();
    return json(res, {
      ok: true,
      completed,
      draft: draft
        ? {
            sessionId: draft.session_id,
            step: draft.step,
            clipIndex: draft.clip_index,
            state,
            updatedAt: draft.updated_at,
            submittedAt: draft.submitted_at,
          }
        : null,
    });
  }
  if (req.method !== "POST") return json(res, { ok: false, error: "method_not_allowed" }, 405);
  return readJson(req, 512 * 1024).then((input) => {
    if (input === null) return json(res, { ok: false, error: "invalid_json" }, 400);
    const parsed = validateProgress(input);
    if (!parsed.ok) return json(res, { ok: false, error: "invalid_progress", details: parsed.errors }, 400);
    const value = parsed.value;
    const now = Date.now();
    const existing = q.draftGet.get(respondentId, value.lang);
    if (existing?.submitted_at) {
      done();
      return json(res, { ok: true, ignored: "submitted" });
    }
    const stateJson = JSON.stringify(value.state);
    if (existing) {
      q.draftUpdate.run(
        value.sessionId, value.step, value.clipIndex, stateJson, now, existing.id
      );
    } else {
      q.draftInsert.run(
        `${respondentId}:${value.lang}:${now}`, respondentId, value.lang,
        value.sessionId, value.step, value.clipIndex, stateJson, now, now
      );
    }
    done();
    return json(res, { ok: true });
  });
}

async function handleStats(res) {
  const counts = {};
  for (const row of q.stats.all()) counts[row.lang] = row.count;
  return json(res, { ok: true, counts });
}

async function handleFeedback(req, res, respondentId, isNew) {
  if (req.method !== "POST") return json(res, { ok: false, error: "method_not_allowed" }, 405);
  const input = await readJson(req);
  if (input === null) return json(res, { ok: false, error: "invalid_json" }, 400);
  const parsed = validateSubmission(input);
  if (!parsed.ok) return json(res, { ok: false, error: "invalid_submission", details: parsed.errors }, 400);
  const value = parsed.value;
  if (!(await verifyTurnstile(req, value.turnstileToken))) {
    return json(res, { ok: false, error: "turnstile_failed" }, 403);
  }
  const finish = (data, status) => {
    if (isNew) setRespondentCookie(req, res, respondentId);
    return json(res, data, status);
  };
  if (q.sessionById.get(value.sessionId)) return finish({ ok: true, duplicate: true });
  if (q.sessionByRespondent.get(respondentId, value.lang)) return finish({ ok: true, duplicate: true });

  const now = Date.now();
  const userAgent = String(req.headers["user-agent"] ?? "").slice(0, 300) || null;
  db.exec("BEGIN");
  try {
    q.sessionInsert.run(
      value.sessionId, now, now, respondentId, value.lang, value.flowVersion,
      value.context.speakerStatus, value.context.playbackDevice, value.context.ttsUse,
      value.closing.lastUse, value.closing.lastUseDetail, value.closing.lastTool,
      value.closing.email, value.closing.wantsPanel ? 1 : 0, userAgent
    );
    value.fixed.forEach((row, index) => q.itemInsert.run(...clipItem(value.sessionId, row, index, now)));
    if (value.custom.attempted) q.itemInsert.run(...customItem(value.sessionId, value.custom, now));
    for (const event of value.events) {
      q.eventInsert.run(value.sessionId, now, event.type, event.at, event.payloadJson);
    }
    q.eventInsert.run(value.sessionId, now, "feedback_submitted", now, "{}");
    q.draftMarkSubmitted.run(now, now, respondentId, value.lang);
    db.exec("COMMIT");
  } catch (error) {
    db.exec("ROLLBACK");
    if (String(error?.message ?? error).includes("UNIQUE constraint failed")) {
      return finish({ ok: true, duplicate: true });
    }
    throw error;
  }
  return finish({ ok: true, duplicate: false }, 201);
}

async function handleExport(req, res, url) {
  if (!ADMIN_TOKEN) return json(res, { ok: false, error: "not_found" }, 404);
  if (req.headers.authorization !== `Bearer ${ADMIN_TOKEN}`) {
    return json(res, { ok: false, error: "unauthorized" }, 401);
  }
  const payload = {
    ok: true,
    sessions: q.exportSessions.all(),
    items: q.exportItems.all(),
    events: q.exportEvents.all(),
    drafts: q.exportDrafts.all(),
  };
  if (url.searchParams.get("format") === "jsonl") {
    const lines = [
      ...payload.sessions.map((row) => JSON.stringify({ table: "sessions", row })),
      ...payload.items.map((row) => JSON.stringify({ table: "items", row })),
      ...payload.events.map((row) => JSON.stringify({ table: "events", row })),
      ...payload.drafts.map((row) => JSON.stringify({ table: "drafts", row })),
    ];
    res.writeHead(200, {
      "Content-Type": "application/x-ndjson; charset=utf-8",
      "Cache-Control": "no-store",
    });
    return res.end(`${lines.join("\n")}\n`);
  }
  return json(res, payload);
}

async function serveStatic(req, res, url) {
  let pathname = decodeURIComponent(url.pathname);
  if (pathname === "/") pathname = "/index.html";
  else if (/^\/(ca|gl|pl)\/?$/.test(pathname)) pathname = "/index.html";
  const filePath = normalize(join(PUBLIC_DIR, pathname));
  if (!filePath.startsWith(PUBLIC_DIR)) {
    res.writeHead(403);
    return res.end("forbidden");
  }
  try {
    const stats = statSync(filePath);
    if (!stats.isFile()) throw new Error("not_file");
    const data = await readFile(filePath);
    const type = MIME[extname(filePath)] ?? "application/octet-stream";
    const headers = { "Content-Type": type };
    if (filePath.endsWith("index.html") || pathname === "/404.html") headers["Cache-Control"] = "no-cache";
    else if (pathname.startsWith("/assets/")) headers["Cache-Control"] = "public, max-age=31536000, immutable";
    else headers["Cache-Control"] = "public, max-age=3600";
    res.writeHead(200, headers);
    return res.end(data);
  } catch {
    const notFound = join(PUBLIC_DIR, "404.html");
    if (existsSync(notFound)) {
      const data = await readFile(notFound);
      res.writeHead(404, { "Content-Type": MIME[".html"], "Cache-Control": "no-cache" });
      return res.end(data);
    }
    res.writeHead(404);
    return res.end("not found");
  }
}

const server = createServer(async (req, res) => {
  securityHeaders(res);
  const url = new URL(req.url ?? "/", `http://${req.headers.host ?? "localhost"}`);
  try {
    if (url.pathname === "/api/health") {
      return json(res, { ok: true, service: "gato-tts-feedback" });
    }
    if (url.pathname === "/api/stats" && req.method === "GET") return await handleStats(res);
    if (url.pathname === "/api/progress") {
      const existing = respondentFrom(req);
      const id = existing ?? crypto.randomUUID();
      return await handleProgress(req, res, url, id, !existing);
    }
    if (url.pathname === "/api/feedback") {
      const existing = respondentFrom(req);
      const id = existing ?? crypto.randomUUID();
      return await handleFeedback(req, res, id, !existing);
    }
    if (url.pathname === "/api/export") return await handleExport(req, res, url);
    if (url.pathname === "/feedback-config.json") {
      const config = JSON.parse(await readFile(join(PUBLIC_DIR, "feedback-config.json"), "utf8"));
      return json(res, { ...config, turnstileSiteKey: TURNSTILE_SITE_KEY || config.turnstileSiteKey || "" });
    }
    if (url.pathname.startsWith("/api/")) return json(res, { ok: false, error: "not_found" }, 404);
    if (req.method !== "GET" && req.method !== "HEAD") return json(res, { ok: false, error: "method_not_allowed" }, 405);
    return await serveStatic(req, res, url);
  } catch (error) {
    console.error(error);
    if (!res.headersSent) return json(res, { ok: false, error: "internal" }, 500);
    res.end();
  }
});

server.listen(PORT, HOST, () => {
  console.log(`feedback server listening on http://${HOST}:${PORT} (db: ${DB_PATH})`);
});
