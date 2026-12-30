// Shared SQLite access for SvelteKit server code and API routes.
// Uses node:sqlite (Node 22.5+/24) so the app runs without wrangler or D1.
// DB_PATH env var selects the file; defaults to ./data/feedback.db.

import { mkdirSync } from "node:fs";
import { dirname, join } from "node:path";
import { DatabaseSync } from "node:sqlite";

export const DB_PATH =
  process.env.DB_PATH ?? join(process.cwd(), "data", "feedback.db");

mkdirSync(dirname(DB_PATH), { recursive: true });

export const db = new DatabaseSync(DB_PATH);
db.exec("PRAGMA journal_mode = WAL");
db.exec("PRAGMA foreign_keys = ON");

// Self-contained schema bootstrap (mirrors migrations/*.sql) so a fresh
// database works without running the migrator first.
db.exec(`
CREATE TABLE IF NOT EXISTS feedback_sessions (
  id text PRIMARY KEY NOT NULL,
  created_at integer NOT NULL,
  updated_at integer NOT NULL,
  lang text NOT NULL,
  flow_version text NOT NULL,
  speaker_status text,
  playback_device text,
  tts_use text,
  last_use text,
  last_use_detail text,
  last_tool text,
  contact_email text,
  wants_panel integer DEFAULT false NOT NULL,
  completed integer DEFAULT false NOT NULL,
  user_agent text,
  cf_country text,
  respondent_id text
);
CREATE TABLE IF NOT EXISTS feedback_items (
  id integer PRIMARY KEY AUTOINCREMENT NOT NULL,
  session_id text NOT NULL,
  created_at integer NOT NULL,
  kind text NOT NULL,
  ordinal integer NOT NULL,
  clip_id text,
  clip_hash text,
  voice text,
  understood text,
  issues_json text DEFAULT '[]' NOT NULL,
  comment text,
  play_count integer,
  completed_playback integer,
  response_ms integer,
  speed real,
  text_length integer,
  categories_json text DEFAULT '[]' NOT NULL,
  custom_text text,
  model_json text,
  synthesis_ms integer,
  attempted integer,
  succeeded integer,
  FOREIGN KEY (session_id) REFERENCES feedback_sessions(id) ON UPDATE no action ON DELETE cascade
);
CREATE TABLE IF NOT EXISTS feedback_events (
  id integer PRIMARY KEY AUTOINCREMENT NOT NULL,
  session_id text NOT NULL,
  created_at integer NOT NULL,
  type text NOT NULL,
  at integer NOT NULL,
  payload_json text DEFAULT '{}' NOT NULL,
  FOREIGN KEY (session_id) REFERENCES feedback_sessions(id) ON UPDATE no action ON DELETE cascade
);
CREATE TABLE IF NOT EXISTS feedback_drafts (
  id text PRIMARY KEY NOT NULL,
  respondent_id text NOT NULL,
  lang text NOT NULL,
  session_id text NOT NULL,
  step text,
  clip_index integer,
  state_json text NOT NULL,
  created_at integer NOT NULL,
  updated_at integer NOT NULL,
  submitted_at integer
);
CREATE UNIQUE INDEX IF NOT EXISTS feedback_drafts_respondent_lang ON feedback_drafts (respondent_id, lang);
CREATE UNIQUE INDEX IF NOT EXISTS feedback_sessions_respondent_lang ON feedback_sessions (respondent_id, lang);
CREATE TABLE IF NOT EXISTS notify_signups (
  email text PRIMARY KEY NOT NULL,
  lang text,
  ui_lang text,
  created_at integer NOT NULL
);
`);

const sessionCols = (db.prepare("PRAGMA table_info(feedback_sessions)").all() as { name: string }[]).map(
  (row) => row.name
);
if (!sessionCols.includes("respondent_id")) {
  db.exec("ALTER TABLE feedback_sessions ADD respondent_id text");
}
const itemCols = (db.prepare("PRAGMA table_info(feedback_items)").all() as { name: string }[]).map(
  (row) => row.name
);
if (!itemCols.includes("model_json")) {
  db.exec("ALTER TABLE feedback_items ADD model_json text");
}

export const q = {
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
  notifyInsert: db.prepare(
    `INSERT INTO notify_signups (email, lang, ui_lang, created_at)
     VALUES (?, ?, ?, ?)
     ON CONFLICT(email) DO UPDATE SET lang = excluded.lang, ui_lang = excluded.ui_lang`
  ),
  exportNotify: db.prepare("SELECT * FROM notify_signups LIMIT 5000"),
};

export function statsCounts(): Record<string, number> {
  const counts: Record<string, number> = {};
  for (const row of q.stats.all() as { lang: string; count: number }[]) {
    counts[row.lang] = row.count;
  }
  return counts;
}
