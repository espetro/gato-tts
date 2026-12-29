import { and, eq } from "drizzle-orm";
import { drizzle } from "drizzle-orm/d1";
import { validateProgress } from "./progress.mjs";
import { feedbackDrafts, feedbackEvents, feedbackItems, feedbackSessions } from "./schema";
import { validateSubmission } from "./validation.mjs";

export interface Env {
  DB: D1Database;
  ASSETS: Fetcher;
  TURNSTILE_SECRET?: string;
  TURNSTILE_SITE_KEY?: string;
  TURNSTILE_BYPASS?: string;
  ADMIN_TOKEN?: string;
  ENVIRONMENT?: string;
}

const JSON_HEADERS = {
  "Content-Type": "application/json; charset=utf-8",
  "Cache-Control": "no-store",
};

const RESPONDENT_COOKIE = "respondent_id";
const COOKIE_MAX_AGE = 60 * 60 * 24 * 365;

function json(data: unknown, status = 200, extraHeaders?: Record<string, string>): Response {
  const headers = new Headers(JSON_HEADERS);
  for (const [key, value] of Object.entries(extraHeaders ?? {})) headers.set(key, value);
  return new Response(JSON.stringify(data), { status, headers });
}

function withSecurityHeaders(response: Response): Response {
  const headers = new Headers(response.headers);
  headers.set("X-Content-Type-Options", "nosniff");
  headers.set("X-Frame-Options", "DENY");
  headers.set("Referrer-Policy", "no-referrer");
  headers.set("Permissions-Policy", "camera=(), microphone=(), geolocation=()");
  return new Response(response.body, { status: response.status, statusText: response.statusText, headers });
}

function respondentFrom(request: Request): string | null {
  const header = request.headers.get("cookie") ?? "";
  for (const part of header.split(";")) {
    const [name, ...rest] = part.trim().split("=");
    if (name === RESPONDENT_COOKIE) {
      const value = rest.join("=").trim();
      if (/^[A-Za-z0-9-]{8,80}$/.test(value)) return value;
    }
  }
  return null;
}

function respondentCookie(request: Request, id: string): string {
  const secure = new URL(request.url).protocol === "https:" ? "; Secure" : "";
  return `${RESPONDENT_COOKIE}=${id}; Path=/; HttpOnly; SameSite=Lax; Max-Age=${COOKIE_MAX_AGE}${secure}`;
}

function newRespondentId(): string {
  return crypto.randomUUID();
}

async function verifyTurnstile(request: Request, env: Env, token: string | null): Promise<boolean> {
  if (!env.TURNSTILE_SECRET) {
    const hostname = new URL(request.url).hostname;
    const local =
      hostname === "127.0.0.1" ||
      hostname === "localhost" ||
      hostname === "::1" ||
      hostname === "[::1]" ||
      hostname.endsWith(".localhost");
    return local || env.TURNSTILE_BYPASS === "true";
  }
  if (!token) return false;
  const body = new FormData();
  body.append("secret", env.TURNSTILE_SECRET);
  body.append("response", token);
  const ip = request.headers.get("CF-Connecting-IP");
  if (ip) body.append("remoteip", ip);
  const response = await fetch("https://challenges.cloudflare.com/turnstile/v0/siteverify", {
    method: "POST",
    body,
  });
  if (!response.ok) return false;
  const result = (await response.json()) as { success?: boolean };
  return result.success === true;
}

async function readJson(request: Request, maxBytes = 64 * 1024): Promise<unknown | null> {
  const length = Number(request.headers.get("content-length") ?? 0);
  if (length > maxBytes) return null;
  const text = await request.text();
  if (text.length > maxBytes) return null;
  try {
    return JSON.parse(text);
  } catch {
    return null;
  }
}

function clipItem(sessionId: string, row: any, ordinal: number, now: number) {
  return {
    sessionId,
    createdAt: now,
    kind: "fixed_clip",
    ordinal,
    clipId: row.clipId,
    clipHash: row.clipHash,
    voice: row.voice,
    understood: row.understood,
    issuesJson: JSON.stringify(row.issues),
    comment: row.comment,
    playCount: row.playCount,
    completedPlayback: row.completedPlayback,
    responseMs: row.responseMs,
    categoriesJson: "[]",
    modelJson: row.model ? JSON.stringify(row.model) : null,
  };
}

function customItem(sessionId: string, row: any, now: number) {
  return {
    sessionId,
    createdAt: now,
    kind: "custom_text",
    ordinal: 0,
    voice: row.voice,
    understood: row.understood,
    issuesJson: JSON.stringify(row.issues),
    comment: row.comment,
    playCount: row.playCount,
    completedPlayback: row.completedPlayback,
    responseMs: row.responseMs,
    speed: row.speed,
    textLength: row.textLength,
    categoriesJson: JSON.stringify(row.categories),
    customText: row.text,
    modelJson: row.model ? JSON.stringify(row.model) : null,
    synthesisMs: row.synthesisMs,
    attempted: row.attempted,
    succeeded: row.succeeded,
  };
}

function chunks<T>(rows: T[], size: number): T[][] {
  const out: T[][] = [];
  for (let index = 0; index < rows.length; index += size) out.push(rows.slice(index, index + size));
  return out;
}

function parseState(stateJson: string): unknown {
  try {
    return JSON.parse(stateJson);
  } catch {
    return null;
  }
}

async function getProgress(request: Request, env: Env, respondentId: string): Promise<Response> {
  const url = new URL(request.url);
  const lang = url.searchParams.get("lang") ?? "";
  if (!/^[a-z]{2,3}$/.test(lang)) return json({ ok: false, error: "invalid_lang" }, 400);
  const db = drizzle(env.DB);
  const [draft, session] = await Promise.all([
    db
      .select()
      .from(feedbackDrafts)
      .where(and(eq(feedbackDrafts.respondentId, respondentId), eq(feedbackDrafts.lang, lang)))
      .limit(1),
    db
      .select({ id: feedbackSessions.id })
      .from(feedbackSessions)
      .where(
        and(
          eq(feedbackSessions.respondentId, respondentId),
          eq(feedbackSessions.lang, lang),
          eq(feedbackSessions.completed, true)
        )
      )
      .limit(1),
  ]);
  const row = draft[0];
  const completed = Boolean(session.length) || Boolean(row?.submittedAt);
  return json({
    ok: true,
    completed,
    draft: row
      ? {
          sessionId: row.sessionId,
          step: row.step,
          clipIndex: row.clipIndex,
          state: parseState(row.stateJson),
          updatedAt: row.updatedAt,
          submittedAt: row.submittedAt,
        }
      : null,
  });
}

async function postProgress(request: Request, env: Env, respondentId: string): Promise<Response> {
  const input = await readJson(request, 512 * 1024);
  if (input === null) return json({ ok: false, error: "invalid_json" }, 400);
  const parsed = validateProgress(input);
  if (!parsed.ok) return json({ ok: false, error: "invalid_progress", details: parsed.errors }, 400);
  const value: any = parsed.value;
  const db = drizzle(env.DB);
  const now = Date.now();
  const existing = await db
    .select()
    .from(feedbackDrafts)
    .where(and(eq(feedbackDrafts.respondentId, respondentId), eq(feedbackDrafts.lang, value.lang)))
    .limit(1);
  const row = existing[0];
  if (row?.submittedAt) return json({ ok: true, ignored: "submitted" });
  const stateJson = JSON.stringify(value.state);
  if (row) {
    await db
      .update(feedbackDrafts)
      .set({
        sessionId: value.sessionId,
        step: value.step,
        clipIndex: value.clipIndex,
        stateJson,
        updatedAt: now,
      })
      .where(eq(feedbackDrafts.id, row.id));
  } else {
    await db.insert(feedbackDrafts).values({
      id: `${respondentId}:${value.lang}:${now}`,
      respondentId,
      lang: value.lang,
      sessionId: value.sessionId,
      step: value.step,
      clipIndex: value.clipIndex,
      stateJson,
      createdAt: now,
      updatedAt: now,
    });
  }
  return json({ ok: true });
}

async function stats(request: Request, env: Env): Promise<Response> {
  const db = drizzle(env.DB);
  const rows = await db
    .select({ lang: feedbackSessions.lang })
    .from(feedbackSessions)
    .where(eq(feedbackSessions.completed, true));
  const counts: Record<string, number> = {};
  for (const row of rows) counts[row.lang] = (counts[row.lang] ?? 0) + 1;
  return json({ ok: true, counts });
}

async function submit(request: Request, env: Env, respondentId: string): Promise<Response> {
  if (request.method !== "POST") return json({ ok: false, error: "method_not_allowed" }, 405);
  const input = await readJson(request);
  if (input === null) return json({ ok: false, error: "invalid_json" }, 400);
  const parsed = validateSubmission(input);
  if (!parsed.ok) return json({ ok: false, error: "invalid_submission", details: parsed.errors }, 400);
  const value = parsed.value as any;
  if (!(await verifyTurnstile(request, env, value.turnstileToken))) {
    return json({ ok: false, error: "turnstile_failed" }, 403);
  }

  const db = drizzle(env.DB);
  const existing = await db
    .select({ id: feedbackSessions.id })
    .from(feedbackSessions)
    .where(eq(feedbackSessions.id, value.sessionId))
    .limit(1);
  if (existing.length) return json({ ok: true, duplicate: true });
  const prior = await db
    .select({ id: feedbackSessions.id })
    .from(feedbackSessions)
    .where(
      and(
        eq(feedbackSessions.respondentId, respondentId),
        eq(feedbackSessions.lang, value.lang),
        eq(feedbackSessions.completed, true)
      )
    )
    .limit(1);
  if (prior.length) return json({ ok: true, duplicate: true });

  const now = Date.now();
  const session = {
    id: value.sessionId,
    createdAt: now,
    updatedAt: now,
    respondentId,
    lang: value.lang,
    flowVersion: value.flowVersion,
    speakerStatus: value.context.speakerStatus,
    playbackDevice: value.context.playbackDevice,
    ttsUse: value.context.ttsUse,
    lastUse: value.closing.lastUse,
    lastUseDetail: value.closing.lastUseDetail,
    lastTool: value.closing.lastTool,
    contactEmail: value.closing.email,
    wantsPanel: value.closing.wantsPanel,
    completed: true,
    userAgent: (request.headers.get("user-agent") ?? "").slice(0, 300) || null,
    cfCountry: (request as any).cf?.country ?? null,
  };

  const statements: any[] = [db.insert(feedbackSessions).values(session)];
  const fixedRows = value.fixed.map((row: any, index: number) => clipItem(value.sessionId, row, index, now));
  for (const rows of chunks<any>(fixedRows, 3)) statements.push(db.insert(feedbackItems).values(rows));
  if (value.custom.attempted) statements.push(db.insert(feedbackItems).values(customItem(value.sessionId, value.custom, now)));
  const eventRows = value.events.map((event: any) => ({
    sessionId: value.sessionId,
    createdAt: now,
    type: event.type,
    at: event.at,
    payloadJson: event.payloadJson,
  }));
  eventRows.push({
    sessionId: value.sessionId,
    createdAt: now,
    type: "feedback_submitted",
    at: now,
    payloadJson: "{}",
  });
  for (const rows of chunks<any>(eventRows, 10)) statements.push(db.insert(feedbackEvents).values(rows));
  statements.push(
    db
      .update(feedbackDrafts)
      .set({ submittedAt: now, updatedAt: now })
      .where(and(eq(feedbackDrafts.respondentId, respondentId), eq(feedbackDrafts.lang, value.lang)))
  );
  try {
    await db.batch(statements as [any, ...any[]]);
  } catch (error) {
    if (String((error as Error).message ?? error).includes("UNIQUE constraint failed")) {
      return json({ ok: true, duplicate: true });
    }
    throw error;
  }
  return json({ ok: true, duplicate: false }, 201);
}

async function exportResponses(request: Request, env: Env): Promise<Response> {
  if (!env.ADMIN_TOKEN) return json({ ok: false, error: "not_found" }, 404);
  const auth = request.headers.get("authorization") ?? "";
  if (auth !== `Bearer ${env.ADMIN_TOKEN}`) return json({ ok: false, error: "unauthorized" }, 401);
  const db = drizzle(env.DB);
  const [sessions, items, events, drafts] = await Promise.all([
    db.select().from(feedbackSessions).limit(1000),
    db.select().from(feedbackItems).limit(5000),
    db.select().from(feedbackEvents).limit(10000),
    db.select().from(feedbackDrafts).limit(2000),
  ]);
  if (new URL(request.url).searchParams.get("format") === "jsonl") {
    const lines = [
      ...sessions.map((row) => JSON.stringify({ table: "sessions", row })),
      ...items.map((row) => JSON.stringify({ table: "items", row })),
      ...events.map((row) => JSON.stringify({ table: "events", row })),
      ...drafts.map((row) => JSON.stringify({ table: "drafts", row })),
    ];
    return new Response(`${lines.join("\n")}\n`, {
      headers: { "Content-Type": "application/x-ndjson; charset=utf-8", "Cache-Control": "no-store" },
    });
  }
  return json({ ok: true, sessions, items, events, drafts });
}

async function feedbackConfig(request: Request, env: Env): Promise<Response> {
  const response = await env.ASSETS.fetch(request);
  if (!response.ok || request.method === "HEAD") return response;
  const config = (await response.json()) as Record<string, unknown>;
  return json({ ...config, turnstileSiteKey: env.TURNSTILE_SITE_KEY ?? config.turnstileSiteKey ?? "" });
}

function respondentContext(request: Request): { id: string; isNew: boolean } {
  const existing = respondentFrom(request);
  if (existing) return { id: existing, isNew: false };
  return { id: newRespondentId(), isNew: true };
}

export default {
  async fetch(request: Request, env: Env): Promise<Response> {
    const url = new URL(request.url);
    if (url.pathname === "/api/health") return withSecurityHeaders(json({ ok: true, service: "gato-tts-feedback" }));
    if (url.pathname === "/api/stats" && request.method === "GET") {
      return withSecurityHeaders(await stats(request, env));
    }
    if (url.pathname === "/api/progress") {
      const { id, isNew } = respondentContext(request);
      const response =
        request.method === "GET"
          ? await getProgress(request, env, id)
          : request.method === "POST"
            ? await postProgress(request, env, id)
            : json({ ok: false, error: "method_not_allowed" }, 405);
      if (isNew && response.ok) {
        const headers = new Headers(response.headers);
        headers.set("Set-Cookie", respondentCookie(request, id));
        return withSecurityHeaders(new Response(response.body, { status: response.status, headers }));
      }
      return withSecurityHeaders(response);
    }
    if (url.pathname === "/api/feedback") {
      const { id, isNew } = respondentContext(request);
      const response = await submit(request, env, id);
      if (isNew && response.ok) {
        const headers = new Headers(response.headers);
        headers.set("Set-Cookie", respondentCookie(request, id));
        return withSecurityHeaders(new Response(response.body, { status: response.status, headers }));
      }
      return withSecurityHeaders(response);
    }
    if (url.pathname === "/api/export") return withSecurityHeaders(await exportResponses(request, env));
    if (url.pathname === "/feedback-config.json") return withSecurityHeaders(await feedbackConfig(request, env));
    if (url.pathname.startsWith("/api/")) return withSecurityHeaders(json({ ok: false, error: "not_found" }, 404));
    if (/^\/(ca|gl|pl)\/?$/.test(url.pathname)) {
      return withSecurityHeaders(await env.ASSETS.fetch(new Request(new URL("/", request.url), request)));
    }
    return withSecurityHeaders(await env.ASSETS.fetch(request));
  },
};
