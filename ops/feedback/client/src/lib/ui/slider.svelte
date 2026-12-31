<script lang="ts">
  import { Slider as Bits } from "bits-ui";

  interface Props {
    min?: number;
    max?: number;
    step?: number;
    value?: number;
    disabled?: boolean;
    ariaLabel?: string;
    ariaValuetext?: string;
    onValueChange?: (value: number) => void;
  }

  let {
    min = 0,
    max = 1,
    step = 1,
    value = $bindable(0),
    disabled = false,
    ariaLabel,
    ariaValuetext,
    onValueChange,
  }: Props = $props();

  const fillPct = $derived(max <= min ? 0 : ((value - min) / (max - min)) * 100);
</script>

<Bits.Root
  type="single"
  {min}
  {max}
  {step}
  {disabled}
  bind:value
  onValueChange={(next) => {
    if (typeof next === "number" && Number.isFinite(next)) onValueChange?.(next);
  }}
  class="relative flex h-8 w-full touch-none items-center"
>
  <div class="relative h-1.5 w-full grow overflow-hidden rounded-full bg-elevated">
    <span class="absolute inset-y-0 left-0 rounded-full bg-accent" style={`width: ${fillPct}%`}></span>
  </div>
  <Bits.Range class="sr-only" />
  <Bits.Thumb
    index={0}
    aria-label={ariaLabel}
    aria-valuetext={ariaValuetext}
    class="block size-4 rounded-full border border-accent bg-white shadow-[0_1px_3px_rgba(26,26,26,0.18)]"
  />
</Bits.Root>
