<script lang="ts">
  import { Progress as Bits } from "bits-ui";

  interface Props {
    value?: number;
    max?: number;
    ariaLabel?: string;
    class?: string;
  }

  let { value = 0, max = 100, ariaLabel, class: className = "" }: Props = $props();
  const pct = $derived(max <= 0 ? 0 : Math.min(100, Math.max(0, (value / max) * 100)));
</script>

<Bits.Root
  {value}
  {max}
  aria-label={ariaLabel}
  class={`relative h-2 w-full overflow-hidden rounded-full bg-elevated ${className}`}
>
  <div class="h-full rounded-full bg-accent transition-[width] duration-200" style={`width: ${pct}%`}></div>
</Bits.Root>
