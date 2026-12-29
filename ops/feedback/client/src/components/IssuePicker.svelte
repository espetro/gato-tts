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
    error?: string;
    disabled?: boolean;
    onchange?: () => void;
  }

  let { form, path, legend, options, error = "", disabled = false, onchange }: Props = $props();
  const field = ff(form, path);
  const name = $derived(String(Array.isArray(path) ? path.join(".") : path));
  const selected = $derived(Array.isArray(field.input) ? field.input : []);

  function toggle(value: string) {
    let next: string[];
    if (value === "nothing") {
      next = selected.includes("nothing") ? [] : ["nothing"];
    } else {
      const withoutNothing = selected.filter((item: string) => item !== "nothing");
      next = withoutNothing.includes(value) ? withoutNothing.filter((item: string) => item !== value) : [...withoutNothing, value];
    }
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
          aria-describedby={error ? `${name}-error` : undefined}
        />
        <span>{option.label}</span>
      </label>
    {/each}
  </div>
  {#if error}
    <p id={`${name}-error`} class="field-error" role="alert">{error}</p>
  {:else if field.errors}
    <p class="field-error" role="alert">{field.errors[0]}</p>
  {/if}
</fieldset>
