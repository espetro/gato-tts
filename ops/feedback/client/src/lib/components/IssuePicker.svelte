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
    error?: string;
    disabled?: boolean;
    onchange?: () => void;
  }

  let { form, path, legend, options, error = "", disabled = false, onchange }: Props = $props();
  const field = ff(form, path);
  let value = $state<string[]>(Array.isArray(field.input) ? field.input : []);

  $effect(() => {
    value = Array.isArray(field.input) ? field.input : [];
  });

  function apply(next: string[]) {
    const current = Array.isArray(field.input) ? field.input : [];
    const hadNothing = current.includes("nothing");
    const hasNothing = next.includes("nothing");
    const resolved = hasNothing && !hadNothing ? ["nothing"] : next.filter((item) => item !== "nothing");
    field.onInput(resolved);
    onchange?.();
  }
</script>

<CheckboxGroup
  {legend}
  {options}
  {disabled}
  bind:value
  error={error || field.errors?.[0] || ""}
  onValueChange={apply}
/>
