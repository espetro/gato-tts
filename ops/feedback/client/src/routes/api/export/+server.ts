import type { RequestHandler } from "./$types";
import { json, q } from "$lib/server/api";

const ADMIN_TOKEN = process.env.ADMIN_TOKEN ?? "";

export const GET: RequestHandler = (event) => {
  if (!ADMIN_TOKEN) return json({ ok: false, error: "not_found" }, { status: 404 });
  if (event.request.headers.get("authorization") !== `Bearer ${ADMIN_TOKEN}`) {
    return json({ ok: false, error: "unauthorized" }, { status: 401 });
  }
  const payload = {
    ok: true,
    sessions: q.exportSessions.all(),
    items: q.exportItems.all(),
    events: q.exportEvents.all(),
    drafts: q.exportDrafts.all(),
    notify: q.exportNotify.all(),
  };
  if (event.url.searchParams.get("format") === "jsonl") {
    const lines = [
      ...payload.sessions.map((row: any) => JSON.stringify({ table: "sessions", row })),
      ...payload.items.map((row: any) => JSON.stringify({ table: "items", row })),
      ...payload.events.map((row: any) => JSON.stringify({ table: "events", row })),
      ...payload.drafts.map((row: any) => JSON.stringify({ table: "drafts", row })),
      ...payload.notify.map((row: any) => JSON.stringify({ table: "notify", row })),
    ];
    return new Response(`${lines.join("\n")}\n`, {
      headers: { "Content-Type": "application/x-ndjson; charset=utf-8", "Cache-Control": "no-store" },
    });
  }
  return json(payload);
};
