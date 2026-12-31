<script lang="ts">
  import { Checkbox as Bits } from "bits-ui";
  import type { Snippet } from "svelte";

  interface Props {
    checked?: boolean;
    disabled?: boolean;
    class?: string;
    children?: Snippet;
    onCheckedChange?: (checked: boolean) => void;
  }

  let {
    checked = $bindable(false),
    disabled = false,
    class: className = "",
    children,
    onCheckedChange,
  }: Props = $props();
</script>

<Bits.Root
  {checked}
  {disabled}
  class={`inline-flex size-4 items-center justify-center rounded border border-black/20 data-[state=checked]:border-accent data-[state=checked]:bg-accent ${className}`}
  onCheckedChange={(next) => {
    const value = next === true;
    checked = value;
    onCheckedChange?.(value);
  }}
>
  {#if children}
    {@render children()}
  {/if}
</Bits.Root>
