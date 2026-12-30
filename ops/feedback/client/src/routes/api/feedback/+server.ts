import type { RequestHandler } from "./$types";
import { clipItem, customItem, json as apiJson, q, readJson, validateSubmission, verifyTurnstile } from "$lib/server/api";
import { db } from "$lib/server/db";
import { respondentId, setRespondentCookie } from "$lib/server/respondent";

export const POST: RequestHandler = async (event) => {
  const input = await readJson(event);
  if (input === null) return apiJson({ ok: false, error: "invalid_json" }, { status: 400 });
  const parsed = validateSubmission(input);
  if (!parsed.ok) {
    return apiJson({ ok: false, error: "invalid_submission", details: parsed.errors }, { status: 400 });
  }
  const value = parsed.value as any;
  if (!(await verifyTurnstile(event, value.turnstileToken))) {
    return apiJson({ ok: false, error: "turnstile_failed" }, { status: 403 });
  }
  const { id: respondent, isNew } = respondentId(event);
  const finish = (data: unknown, status = 200) => {
    if (isNew) setRespondentCookie(event, respondent);
    return apiJson(data, { status });
  };
  if (q.sessionById.get(value.sessionId)) return finish({ ok: true, duplicate: true });
  if (q.sessionByRespondent.get(respondent, value.lang)) return finish({ ok: true, duplicate: true });

  const now = Date.now();
  const userAgent = (event.request.headers.get("user-agent") ?? "").slice(0, 300) || null;
  db.exec("BEGIN");
  try {
    q.sessionInsert.run(
      value.sessionId, now, now, respondent, value.lang, value.flowVersion,
      value.context.speakerStatus, value.context.playbackDevice, value.context.ttsUse,
      value.closing.lastUse, value.closing.lastUseDetail, value.closing.lastTool,
      value.closing.email, value.closing.wantsPanel ? 1 : 0, userAgent
    );
    value.fixed.forEach((row: any, index: number) => q.itemInsert.run(...clipItem(value.sessionId, row, index, now)));
    if (value.custom.attempted) q.itemInsert.run(...customItem(value.sessionId, value.custom, now));
    for (const ev of value.events) {
      q.eventInsert.run(value.sessionId, now, ev.type, ev.at, ev.payloadJson);
    }
    q.eventInsert.run(value.sessionId, now, "feedback_submitted", now, "{}");
    q.draftMarkSubmitted.run(now, now, respondent, value.lang);
    db.exec("COMMIT");
  } catch (err) {
    db.exec("ROLLBACK");
    if (String((err as Error)?.message ?? err).includes("UNIQUE constraint failed")) {
      return finish({ ok: true, duplicate: true });
    }
    throw err;
  }
  return finish({ ok: true, duplicate: false }, 201);
};
