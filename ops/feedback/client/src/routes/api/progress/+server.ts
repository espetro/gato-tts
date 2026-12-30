import { json } from "@sveltejs/kit";
import type { RequestHandler } from "./$types";
import { readJson, validateProgress } from "$lib/server/api";
import { q } from "$lib/server/db";
import { respondentId, setRespondentCookie } from "$lib/server/respondent";

function draftPayload(draft: any, session: any) {
  let state = null;
  if (draft?.state_json) {
    try {
      state = JSON.parse(draft.state_json);
    } catch {
      state = null;
    }
  }
  return {
    ok: true,
    completed: Boolean(session) || Boolean(draft?.submitted_at),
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
  };
}

export const GET: RequestHandler = (event) => {
  const lang = event.url.searchParams.get("lang") ?? "";
  if (!/^[a-z]{2,3}$/.test(lang)) return json({ ok: false, error: "invalid_lang" }, { status: 400 });
  const { id, isNew } = respondentId(event);
  const draft = q.draftGet.get(id, lang) as any;
  const session = q.sessionByRespondent.get(id, lang) as any;
  if (isNew) setRespondentCookie(event, id);
  return json(draftPayload(draft, session));
};

export const POST: RequestHandler = async (event) => {
  const input = await readJson(event, 512 * 1024);
  if (input === null) return json({ ok: false, error: "invalid_json" }, { status: 400 });
  const parsed = validateProgress(input);
  if (!parsed.ok) {
    return json({ ok: false, error: "invalid_progress", details: parsed.errors }, { status: 400 });
  }
  const value = parsed.value as any;
  const { id, isNew } = respondentId(event);
  const existing = q.draftGet.get(id, value.lang) as any;
  if (existing?.submitted_at) {
    if (isNew) setRespondentCookie(event, id);
    return json({ ok: true, ignored: "submitted" });
  }
  const now = Date.now();
  const stateJson = JSON.stringify(value.state);
  if (existing) {
    q.draftUpdate.run(value.sessionId, value.step, value.clipIndex, stateJson, now, existing.id);
  } else {
    q.draftInsert.run(
      `${id}:${value.lang}:${now}`, id, value.lang,
      value.sessionId, value.step, value.clipIndex, stateJson, now, now
    );
  }
  if (isNew) setRespondentCookie(event, id);
  return json({ ok: true });
};
