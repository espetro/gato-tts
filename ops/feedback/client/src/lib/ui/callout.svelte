<script lang="ts">
  import type { Snippet } from "svelte";

  interface Props {
    tone?: "info" | "success" | "warning" | "danger";
    title: string;
    children?: Snippet;
    class?: string;
  }

  let { tone = "info", title, children, class: className = "" }: Props = $props();

  const tones = {
    info: "border-black/10 bg-elevated text-ink",
    success: "border-live/30 bg-live-soft text-ink",
    warning: "border-warning/35 bg-warning-soft text-ink",
    danger: "border-error/30 bg-error-soft text-ink",
  };
</script>

<div role="note" class={`rounded-[14px] border px-4 py-4 ${tones[tone]} ${className}`}>
  <p class="m-0 text-[15px] font-semibold tracking-tight" style="font-family: var(--font-display)">{title}</p>
  {#if children}
    <div class="mt-2.5 min-w-0 text-[15px] leading-[1.5] text-ink">
      {@render children()}
    </div>
  {/if}
</div>
