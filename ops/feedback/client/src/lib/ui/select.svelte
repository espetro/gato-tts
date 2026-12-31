<script lang="ts">
  import { Select as Bits } from "bits-ui";

  interface Item {
    value: string;
    label: string;
  }

  interface Props {
    id?: string;
    items: Item[];
    value?: string;
    placeholder?: string;
    ariaLabel?: string;
    class?: string;
    compact?: boolean;
    onValueChange?: (value: string) => void;
  }

  let {
    id,
    items,
    value = $bindable(""),
    placeholder = "…",
    ariaLabel,
    class: className = "",
    compact = false,
    onValueChange,
  }: Props = $props();

  const selectedLabel = $derived(items.find((item) => item.value === value)?.label ?? "");
</script>

<Bits.Root
  type="single"
  {items}
  bind:value
  onValueChange={(next) => {
    if (typeof next === "string") onValueChange?.(next);
  }}
>
  <Bits.Trigger
    {id}
    aria-label={ariaLabel}
    class={`inline-flex w-full items-center justify-between rounded-xl border border-black/10 bg-white text-left text-ink ${
      compact ? "min-h-9 px-2.5 py-1.5 text-[13px]" : "min-h-12 px-3.5 py-3 text-[15px] leading-normal"
    } ${className}`}
  >
    <Bits.Value placeholder={selectedLabel || placeholder} />
  </Bits.Trigger>
  <Bits.Portal>
    <Bits.Content
      class="z-50 max-h-72 overflow-auto rounded-[10px] border border-black/10 bg-white p-1 shadow-md"
    >
      <Bits.Viewport>
        {#each items as item (item.value)}
          <Bits.Item
            class="flex cursor-pointer items-center rounded-md px-3 py-2 text-sm data-highlighted:bg-elevated"
            value={item.value}
            label={item.label}
          >
            {item.label}
          </Bits.Item>
        {/each}
      </Bits.Viewport>
    </Bits.Content>
  </Bits.Portal>
</Bits.Root>
