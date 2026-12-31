<script lang="ts">
  import { field as ff } from "../field.svelte";
  import RadioGroup from "$lib/ui/radio-group.svelte";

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
  let value = $state(String(field.input ?? ""));

  $effect(() => {
    value = String(field.input ?? "");
  });
</script>

<RadioGroup
  {legend}
  {options}
  {name}
  {disabled}
  bind:value
  error={field.errors?.[0] ?? ""}
  onValueChange={(next) => {
    field.onInput(next);
    onchange?.();
  }}
/>
