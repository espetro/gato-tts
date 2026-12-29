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

  function choose(value: string) {
    field.onInput(value);
    onchange?.();
  }
</script>

<fieldset {disabled}>
  <legend>{legend}</legend>
  <div class="chip-row">
    {#each options as option (option.value)}
      <label class="chip">
        <input
          type="radio"
          {name}
          value={option.value}
          checked={field.input === option.value}
          disabled={disabled}
          onfocus={field.props.onfocus}
          onchange={() => choose(option.value)}
        />
        <span>{option.label}</span>
      </label>
    {/each}
  </div>
  {#if field.errors}
    <p class="field-error" role="alert">{field.errors[0]}</p>
  {/if}
</fieldset>
