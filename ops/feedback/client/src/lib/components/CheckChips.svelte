<script lang="ts">
  import { field as ff } from "../field.svelte";
  import CheckboxGroup from "$lib/ui/checkbox-group.svelte";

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
  let value = $state<string[]>(Array.isArray(field.input) ? field.input : []);

  $effect(() => {
    value = Array.isArray(field.input) ? field.input : [];
  });
</script>

<CheckboxGroup
  {legend}
  {options}
  {disabled}
  bind:value
  error={field.errors?.[0] ?? ""}
  onValueChange={(next) => {
    field.onInput(next);
    onchange?.();
  }}
/>
