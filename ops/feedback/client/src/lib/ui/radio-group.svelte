<script lang="ts">
  import { RadioGroup as Bits } from "bits-ui";

  interface Option {
    value: string;
    label: string;
  }

  interface Props {
    legend: string;
    options: Option[];
    value?: string;
    name?: string;
    disabled?: boolean;
    error?: string;
    onValueChange?: (value: string) => void;
  }

  let {
    legend,
    options,
    value = $bindable(""),
    name,
    disabled = false,
    error = "",
    onValueChange,
  }: Props = $props();
</script>

<fieldset {disabled} class="m-0 border-0 p-0">
  <legend class="mb-2.5 p-0 text-[15px] font-semibold tracking-tight">{legend}</legend>
  <Bits.Root
    {name}
    {disabled}
    bind:value
    onValueChange={(next) => {
      if (typeof next === "string") onValueChange?.(next);
    }}
    class="flex flex-wrap gap-2"
  >
    {#each options as option (option.value)}
      <Bits.Item
        value={option.value}
        class="inline-flex min-h-11 cursor-pointer items-center gap-2 rounded-full border border-black/10 bg-white px-3.5 py-2 text-[14px] leading-snug data-[state=checked]:border-accent data-[state=checked]:bg-accent-soft"
      >
        {option.label}
      </Bits.Item>
    {/each}
  </Bits.Root>
  {#if error}
    <p class="mt-1.5 text-[13px] text-error" role="alert">{error}</p>
  {/if}
</fieldset>
