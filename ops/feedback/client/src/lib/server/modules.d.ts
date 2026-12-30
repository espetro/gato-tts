declare module "*progress.mjs" {
  export function validateProgress(input: unknown): { ok: boolean; value?: any; errors?: unknown };
}

declare module "*validation.mjs" {
  export function validateSubmission(input: unknown): { ok: boolean; value?: any; errors?: unknown };
}
