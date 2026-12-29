import { integer, real, sqliteTable, text, uniqueIndex } from "drizzle-orm/sqlite-core";

export const feedbackSessions = sqliteTable(
  "feedback_sessions",
  {
    id: text("id").primaryKey(),
    createdAt: integer("created_at").notNull(),
    updatedAt: integer("updated_at").notNull(),
    respondentId: text("respondent_id"),
    lang: text("lang").notNull(),
    flowVersion: text("flow_version").notNull(),
    speakerStatus: text("speaker_status"),
    playbackDevice: text("playback_device"),
    ttsUse: text("tts_use"),
    lastUse: text("last_use"),
    lastUseDetail: text("last_use_detail"),
    lastTool: text("last_tool"),
    contactEmail: text("contact_email"),
    wantsPanel: integer("wants_panel", { mode: "boolean" }).notNull().default(false),
    completed: integer("completed", { mode: "boolean" }).notNull().default(false),
    userAgent: text("user_agent"),
    cfCountry: text("cf_country"),
  },
  (table) => ({
    byRespondentLang: uniqueIndex("feedback_sessions_respondent_lang").on(
      table.respondentId,
      table.lang
    ),
  })
);

export const feedbackDrafts = sqliteTable(
  "feedback_drafts",
  {
    id: text("id").primaryKey(),
    respondentId: text("respondent_id").notNull(),
    lang: text("lang").notNull(),
    sessionId: text("session_id").notNull(),
    step: text("step"),
    clipIndex: integer("clip_index"),
    stateJson: text("state_json").notNull(),
    createdAt: integer("created_at").notNull(),
    updatedAt: integer("updated_at").notNull(),
    submittedAt: integer("submitted_at"),
  },
  (table) => ({
    byRespondentLang: uniqueIndex("feedback_drafts_respondent_lang").on(
      table.respondentId,
      table.lang
    ),
  })
);

export const feedbackItems = sqliteTable("feedback_items", {
  id: integer("id").primaryKey({ autoIncrement: true }),
  sessionId: text("session_id")
    .notNull()
    .references(() => feedbackSessions.id, { onDelete: "cascade" }),
  createdAt: integer("created_at").notNull(),
  kind: text("kind").notNull(),
  ordinal: integer("ordinal").notNull(),
  clipId: text("clip_id"),
  clipHash: text("clip_hash"),
  voice: text("voice"),
  understood: text("understood"),
  issuesJson: text("issues_json").notNull().default("[]"),
  comment: text("comment"),
  playCount: integer("play_count"),
  completedPlayback: integer("completed_playback", { mode: "boolean" }),
  responseMs: integer("response_ms"),
  speed: real("speed"),
  textLength: integer("text_length"),
  categoriesJson: text("categories_json").notNull().default("[]"),
  customText: text("custom_text"),
  modelJson: text("model_json"),
  synthesisMs: integer("synthesis_ms"),
  attempted: integer("attempted", { mode: "boolean" }),
  succeeded: integer("succeeded", { mode: "boolean" }),
});

export const feedbackEvents = sqliteTable("feedback_events", {
  id: integer("id").primaryKey({ autoIncrement: true }),
  sessionId: text("session_id")
    .notNull()
    .references(() => feedbackSessions.id, { onDelete: "cascade" }),
  createdAt: integer("created_at").notNull(),
  type: text("type").notNull(),
  at: integer("at").notNull(),
  payloadJson: text("payload_json").notNull().default("{}"),
});
