<script lang="ts">
  import type { HTMLInputAttributes } from "svelte/elements";

  interface Props {
    id: string;
    name?: string;
    type?: "text" | "email";
    value?: string;
    placeholder?: string;
    maxlength?: number;
    autocomplete?: HTMLInputAttributes["autocomplete"];
    inputmode?: HTMLInputAttributes["inputmode"];
    invalid?: boolean;
    describedby?: string;
    oninput?: (event: Event) => void;
    onfocus?: (event: FocusEvent) => void;
    onblur?: (event: FocusEvent) => void;
  }

  let {
    id,
    name,
    type = "text",
    value = $bindable(""),
    placeholder,
    maxlength,
    autocomplete,
    inputmode,
    invalid = false,
    describedby,
    oninput,
    onfocus,
    onblur,
  }: Props = $props();
</script>

<input
  {id}
  {name}
  {type}
  {placeholder}
  {maxlength}
  {autocomplete}
  {inputmode}
  bind:value
  {oninput}
  {onfocus}
  {onblur}
  aria-invalid={invalid ? "true" : undefined}
  aria-describedby={describedby}
  class="w-full rounded-xl border border-black/10 bg-white px-3.5 py-3 text-[15px] leading-normal text-ink"
/>
