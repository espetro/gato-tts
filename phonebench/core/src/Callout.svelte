<script lang="ts">
  import type { Snippet } from "svelte";
  type Kind = "info" | "help" | "warn" | "error" | "success";
  let { kind = "info", title, children, onclose }: { kind?: Kind; title?: string; children: Snippet; onclose?: () => void } = $props();
  const look = { info: ["alert-info", "i"], help: ["", "?"], warn: ["alert-warning", "!"], error: ["alert-error", "×"], success: ["alert-success", "✓"] } as const;
</script>

<div role={kind === "error" ? "alert" : "status"} class="alert alert-soft text-base-content items-start gap-3 text-start text-sm {look[kind][0]}">
  <span aria-hidden="true" class="grid size-5 shrink-0 place-items-center rounded-full border border-current text-xs font-bold">{look[kind][1]}</span>
  <div class="min-w-0">
    {#if title}<p class="font-semibold">{title}</p>{/if}
    {@render children()}
  </div>
  {#if onclose}<button type="button" class="btn btn-ghost btn-xs" aria-label="Close" onclick={onclose}>✕</button>{/if}
</div>
