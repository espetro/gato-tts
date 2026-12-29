export interface DemoLanguage {
  code: string;
  name: string;
  repo?: string;
  revision?: string;
  examples?: string[];
  [key: string]: unknown;
}

export interface ClipModel {
  repo: string | null;
  revision: string | null;
}

export interface Clip {
  id: string;
  voice: string;
  kind: string;
  text: string;
  file: string;
  sha256: string;
  seconds: number;
  model?: ClipModel;
}

export interface ClipManifest {
  languages: { lang: string; clips: Clip[] }[];
}

export interface FeedbackConfig {
  flowVersion: string;
  turnstileSiteKey?: string;
}

export interface LanguageStats {
  [lang: string]: number;
}

export interface AppData {
  config: FeedbackConfig;
  clips: ClipManifest;
  languages: DemoLanguage[];
  stats: LanguageStats;
}

export interface ProgressDraft {
  sessionId: string;
  lang: string;
  step?: string;
  clipIndex?: number;
  state: Record<string, unknown>;
  events?: { type: string; at: number; payload?: unknown; payloadJson?: string }[];
  updatedAt?: number;
  submittedAt?: number | null;
}
