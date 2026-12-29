import { drizzle } from "drizzle-orm/d1";
import { eq } from "drizzle-orm";
import { feedbackEvents, feedbackItems, feedbackSessions } from "./schema";
import { validateSubmission } from "./validation.mjs";

export interface Env {
  DB: D1Database;
  ASSETS: Fetcher;
  TURNSTILE_SECRET?: string;
  TURNSTILE_SITE_KEY?: string;
  ADMIN_TOKEN?: string;
  ENVIRONMENT?: string;
}

const JSON_HEADERS = {
  "Content-Type": "application/json; charset=utf-8",
  "Cache-Control": "no-store",
};

function json(data: unknown, status = 200): Response {
  return new Response(JSON.stringify(data), { status, headers: JSON_HEADERS });
}

function withSecurityHeaders(response: Response): Response {
  const headers = new Headers(response.headers);
  headers.set("X-Content-Type-Options", "nosniff");
  headers.set("X-Frame-Options", "DENY");
  headers.set("Referrer-Policy", "no-referrer");
  headers.set("Permissions-Policy", "camera=(), microphone=(), geolocation=()");
  return new Response(response.body, { status: response.status, statusText: response.statusText, headers });
}

async function verifyTurnstile(request: Request, env: Env, token: string | null): Promise<boolean> {
  if (!env.TURNSTILE_SECRET) {
    const hostname = new URL(request.url).hostname;
    return hostname === "127.0.0.1" || hostname === "localhost" || hostname === "::1" || hostname === "[::1]" || hostname.endsWith(".localhost");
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

async function readJson(request: Request): Promise<unknown | null> {
  const length = Number(request.headers.get("content-length") ?? 0);
  if (length > 64 * 1024) return null;
  const text = await request.text();
  if (text.length > 64 * 1024) return null;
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

async function submit(request: Request, env: Env): Promise<Response> {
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

  const now = Date.now();
  const session = {
    id: value.sessionId,
    createdAt: now,
    updatedAt: now,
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
  const [sessions, items, events] = await Promise.all([
    db.select().from(feedbackSessions).limit(1000),
    db.select().from(feedbackItems).limit(5000),
    db.select().from(feedbackEvents).limit(10000),
  ]);
  if (new URL(request.url).searchParams.get("format") === "jsonl") {
    const lines = [
      ...sessions.map((row) => JSON.stringify({ table: "sessions", row })),
      ...items.map((row) => JSON.stringify({ table: "items", row })),
      ...events.map((row) => JSON.stringify({ table: "events", row })),
    ];
    return new Response(`${lines.join("\n")}\n`, {
      headers: { "Content-Type": "application/x-ndjson; charset=utf-8", "Cache-Control": "no-store" },
    });
  }
  return json({ ok: true, sessions, items, events });
}

async function feedbackConfig(request: Request, env: Env): Promise<Response> {
  const response = await env.ASSETS.fetch(request);
  if (!response.ok || request.method === "HEAD") return response;
  const config = (await response.json()) as Record<string, unknown>;
  return json({ ...config, turnstileSiteKey: env.TURNSTILE_SITE_KEY ?? config.turnstileSiteKey ?? "" });
}

export default {
  async fetch(request: Request, env: Env): Promise<Response> {
    const url = new URL(request.url);
    if (url.pathname === "/api/health") return withSecurityHeaders(json({ ok: true, service: "gato-tts-feedback" }));
    if (url.pathname === "/api/feedback") return withSecurityHeaders(await submit(request, env));
    if (url.pathname === "/api/export") return withSecurityHeaders(await exportResponses(request, env));
    if (url.pathname === "/feedback-config.json") return withSecurityHeaders(await feedbackConfig(request, env));
    if (url.pathname.startsWith("/api/")) return withSecurityHeaders(json({ ok: false, error: "not_found" }, 404));
    if (/^\/(ca|gl|pl)\/?$/.test(url.pathname)) {
      return withSecurityHeaders(await env.ASSETS.fetch(new Request(new URL("/", request.url), request)));
    }
    return withSecurityHeaders(await env.ASSETS.fetch(request));
  },
};
