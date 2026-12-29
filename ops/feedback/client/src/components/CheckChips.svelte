<script lang="ts">
  import { field as ff } from "../lib/field.svelte";

  interface Option {
    value: string;
    label: string;
  }

  interface Props {
    form: any;
    path: any;
    legend: string;
    options: Option[];
    disabled?: boolean;
    onchange?: () => void;
  }

  let { form, path, legend, options, disabled = false, onchange }: Props = $props();
  const field = ff(form, path);
  const name = $derived(String(Array.isArray(path) ? path.join(".") : path));
  const selected = $derived(Array.isArray(field.input) ? field.input : []);

  function toggle(value: string) {
    const next = selected.includes(value) ? selected.filter((item: string) => item !== value) : [...selected, value];
    field.onInput(next);
    onchange?.();
  }
</script>

<fieldset {disabled}>
  <legend>{legend}</legend>
  <div class="chip-row">
    {#each options as option (option.value)}
      <label class="chip">
        <input
          type="checkbox"
          {name}
          value={option.value}
          checked={selected.includes(option.value)}
          disabled={disabled}
          onfocus={field.props.onfocus}
          onchange={() => toggle(option.value)}
        />
        <span>{option.label}</span>
      </label>
    {/each}
  </div>
  {#if field.errors}
    <p class="field-error" role="alert">{field.errors[0]}</p>
  {/if}
</fieldset>
