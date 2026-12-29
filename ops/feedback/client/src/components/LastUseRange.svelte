<script lang="ts">
  import { field as ff } from "../lib/field.svelte";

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
  const currentIndex = $derived(index);
  const current = $derived(index >= 0 ? options[index] : undefined);
  const thumbIndex = $derived(index >= 0 ? index : 0);

  function choose(event: Event) {
    const value = Number((event.currentTarget as HTMLInputElement).value);
    field.onInput(options[value]?.value);
    onchange?.();
  }
</script>

<div class="range-field" class:disabled class:unset={index < 0}>
  <span class="field-label">{label}</span>
  <input
    type="range"
    min="0"
    max={Math.max(0, options.length - 1)}
    step="1"
    value={thumbIndex}
    disabled={disabled}
    aria-valuetext={current?.label ?? emptyLabel}
    aria-label={label}
    oninput={choose}
    onfocus={field.props.onfocus}
    onblur={field.props.onblur}
  />
  <div class="range-labels" aria-hidden="true">
    {#each options as option, optionIndex (optionIndex)}
      <span class:active={optionIndex === currentIndex}>{option.label}</span>
    {/each}
  </div>
  {#if index < 0 && emptyLabel}
    <p class="fineprint range-empty">{emptyLabel}</p>
  {/if}
  {#if field.errors}
    <p class="field-error" role="alert">{field.errors[0]}</p>
  {/if}
</div>

<style>
  .range-field {
    margin-top: 18px;
  }
  .range-field.disabled {
    opacity: 0.6;
  }
  .range-field.unset input[type="range"] {
    opacity: 0.55;
  }
  .range-empty {
    margin: 6px 0 0;
  }
  .range-labels {
    display: flex;
    justify-content: space-between;
    gap: 6px;
    margin-top: 6px;
    color: var(--muted-strong);
    font-size: var(--text-micro);
    font-weight: 650;
    text-align: center;
  }
  .range-labels span {
    flex: 1;
    min-width: 0;
  }
  .range-labels span.active {
    color: var(--accent-dark);
    font-weight: 800;
  }
</style>
