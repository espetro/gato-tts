<script lang="ts">
  import Progress from "$lib/ui/progress.svelte";

  interface Step {
    id: string;
    label: string;
    enabled: boolean;
  }

  interface Props {
    label: string;
    detail: string;
    value: number;
    max?: number;
    ariaLabel: string;
    steps?: Step[];
    currentIndex?: number;
    badge?: string;
    onselect?: (index: number) => void;
  }

  let { label, detail, value, max = 100, ariaLabel, steps = [], currentIndex = 0, badge = "", onselect }: Props = $props();
</script>

<div class="mb-7">
  <div class="mb-2.5 flex items-baseline justify-between gap-4 text-[13px] leading-none tracking-tight">
    <span class="flex min-w-0 items-center gap-2.5">
      <span class="truncate font-semibold">{label}</span>
      {#if badge}
        <span class="step-badge"><i aria-hidden="true"></i>{badge}</span>
      {/if}
    </span>
    <span class="shrink-0 tabular-nums text-muted-strong">{detail}</span>
  </div>
  <div class="relative">
    <Progress {value} {max} {ariaLabel} />
    {#if steps.length > 1}
      <div class="pointer-events-none absolute inset-0">
        {#each steps as step, index (step.id)}
          {@const pct = steps.length > 1 ? (index / (steps.length - 1)) * 100 : 0}
          <button
            type="button"
            class={[
              "pointer-events-auto absolute top-1/2 flex size-5 -translate-x-1/2 -translate-y-1/2 items-center justify-center rounded-full",
              step.enabled ? "cursor-pointer" : "cursor-not-allowed",
            ]}
            style={`left: ${pct}%`}
            disabled={!step.enabled}
            aria-label={step.label}
            title={step.label}
            onclick={() => onselect?.(index)}
          >
            <span
              class={[
                "block rounded-full transition-all",
                index < currentIndex && "size-3 border-2 border-white bg-accent",
                index === currentIndex && "size-3.5 border-2 border-accent bg-white",
                index > currentIndex && "size-2 border border-muted-strong/50 bg-white",
              ]}
            ></span>
          </button>
        {/each}
      </div>
    {/if}
  </div>
</div>

<style>
  .step-badge {
    display: inline-flex;
    flex: 0 0 auto;
    align-items: center;
    gap: 5px;
    padding: 2px 8px;
    border: 1px solid rgba(26, 26, 26, 0.12);
    border-radius: var(--radius-pill);
    background: #fff;
    color: var(--muted-strong);
    font-size: 11px;
    font-weight: 650;
    letter-spacing: 0.04em;
    line-height: 1.4;
  }
  .step-badge i {
    width: 6px;
    height: 6px;
    border-radius: 999px;
    background: var(--muted-strong);
  }
</style>
