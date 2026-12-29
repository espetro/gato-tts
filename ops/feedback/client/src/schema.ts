import * as v from "valibot";

const understood = v.optional(v.picklist(["yes", "partly", "no"]));
const issues = v.optional(v.array(v.string()));
const model = v.optional(
  v.nullable(
    v.object({
      repo: v.nullable(v.string()),
      revision: v.nullable(v.string()),
    })
  )
);
const playback = {
  playCount: v.optional(v.number()),
  completedPlayback: v.optional(v.boolean()),
  responseMs: v.optional(v.nullable(v.number())),
};

export const feedbackSchema = v.object({
  sessionId: v.string(),
  lang: v.string(),
  flowVersion: v.string(),
  context: v.object({
    speakerStatus: v.optional(v.picklist(["native", "fluent", "learner"])),
    playbackDevice: v.optional(v.picklist(["headphones", "phone-speaker", "computer-speaker"])),
    ttsUse: v.optional(v.string()),
  }),
  fixed: v.array(
    v.object({
      clipId: v.string(),
      clipHash: v.optional(v.string()),
      voice: v.optional(v.string()),
      understood,
      issues,
      comment: v.optional(v.string()),
      model,
      ...playback,
    })
  ),
  custom: v.object({
    attempted: v.optional(v.boolean()),
    succeeded: v.optional(v.boolean()),
    skipped: v.optional(v.boolean()),
    voice: v.optional(v.picklist(["female", "male"])),
    speed: v.optional(v.number()),
    textLength: v.optional(v.number()),
    categories: v.optional(v.array(v.string())),
    understood,
    issues,
    comment: v.optional(v.string()),
    shareExactText: v.optional(v.boolean()),
    text: v.optional(v.string()),
    synthesisMs: v.optional(v.nullable(v.number())),
    model,
    ...playback,
  }),
  closing: v.object({
    lastUse: v.optional(
      v.picklist(["today", "this-week", "this-month", "longer-ago", "never", "prefer-not-to-say"])
    ),
    lastUseDetail: v.optional(v.string()),
    lastTool: v.optional(v.string()),
    wantsPanel: v.optional(v.boolean()),
    email: v.optional(v.string()),
  }),
});

export type FeedbackFormSchema = typeof feedbackSchema;
export type FeedbackInput = v.InferInput<FeedbackFormSchema>;
export type FeedbackOutput = v.InferOutput<FeedbackFormSchema>;
