<script lang="ts">
  import { Checkbox as Bits } from "bits-ui";

  interface Option {
    value: string;
    label: string;
  }

  interface Props {
    legend: string;
    options: Option[];
    value?: string[];
    disabled?: boolean;
    error?: string;
    onValueChange?: (value: string[]) => void;
  }

  let {
    legend,
    options,
    value = $bindable<string[]>([]),
    disabled = false,
    error = "",
    onValueChange,
  }: Props = $props();

  function toggle(item: string) {
    const selected = Array.isArray(value) ? value : [];
    const next = selected.includes(item)
      ? selected.filter((entry) => entry !== item)
      : [...selected, item];
    value = next;
    onValueChange?.(next);
  }
</script>

<fieldset {disabled} class="m-0 border-0 p-0">
  <legend class="mb-2.5 p-0 text-[15px] font-semibold tracking-tight">{legend}</legend>
  <div class="flex flex-wrap gap-2">
    {#each options as option (option.value)}
      <Bits.Root
        checked={(value ?? []).includes(option.value)}
        {disabled}
        onCheckedChange={() => toggle(option.value)}
        class="inline-flex cursor-pointer items-center gap-2 rounded-full border border-black/20 bg-white px-3 py-2 data-[state=checked]:border-accent data-[state=checked]:bg-accent-soft"
      >
        {option.label}
      </Bits.Root>
    {/each}
  </div>
  {#if error}
    <p class="mt-1.5 text-[13px] text-error" role="alert">{error}</p>
  {/if}
</fieldset>
