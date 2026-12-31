<script lang="ts">
  import { field as ff } from "../field.svelte";
  import Label from "$lib/ui/label.svelte";
  import Slider from "$lib/ui/slider.svelte";

  interface Option {
    value: string | undefined;
    label: string;
  }

  interface Props {
    form: any;
    path: any;
    label: string;
    options: Option[];
    emptyLabel?: string;
    disabled?: boolean;
    onchange?: () => void;
  }

  let { form, path, label, options, emptyLabel = "", disabled = false, onchange }: Props = $props();
  const field = ff(form, path);
  const index = $derived(options.findIndex((option) => option.value === field.input));
  const current = $derived(index >= 0 ? options[index] : undefined);
  const thumbIndex = $derived(index >= 0 ? index : 0);

  function selectIndex(next: number) {
    field.onInput(options[next]?.value);
    onchange?.();
  }
  const rows = $derived(options.length > 4 ? 3 : 2);
</script>

<div class={["field", disabled && "opacity-60"]}>
  <Label>{label}</Label>
  <div class={index < 0 ? "opacity-70" : ""}>
    <Slider
      min={0}
      max={Math.max(0, options.length - 1)}
      step={1}
      value={thumbIndex}
      {disabled}
      ariaLabel={label}
      ariaValuetext={current?.label ?? emptyLabel}
      onValueChange={selectIndex}
    />
  </div>
  <div class={rows === 3 ? "relative mt-2.5 h-16" : "relative mt-2.5 h-10"}>
    {#each options as option, optionIndex (optionIndex)}
      {@const frac = options.length > 1 ? optionIndex / (options.length - 1) : 0.5}
      {@const row = optionIndex % rows}
      <button
        type="button"
        class={[
          "absolute whitespace-nowrap bg-transparent p-0 text-[11px] font-medium leading-snug text-muted-strong",
          optionIndex === 0
            ? "-translate-x-0"
            : optionIndex === options.length - 1
              ? "-translate-x-full"
              : "-translate-x-1/2",
          row === 0 ? "top-0" : row === 1 ? "top-5" : "top-10",
          optionIndex === index && "font-extrabold text-accent-dark",
        ]}
        style={`left: calc(8px + ${frac} * (100% - 16px))`}
        disabled={disabled}
        onclick={() => selectIndex(optionIndex)}
      >
        {option.label}
      </button>
    {/each}
  </div>
  {#if index < 0 && emptyLabel && !field.errors}
    <p class="mt-1.5 text-[13px] text-muted-strong">{emptyLabel}</p>
  {/if}
  {#if field.errors}
    <p class="mt-1.5 text-[13px] text-error" role="alert">{field.errors[0]}</p>
  {/if}
</div>
