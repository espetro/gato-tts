<script lang="ts">
  import { Textarea as Bits } from "bits-ui";

  interface Props {
    id: string;
    name?: string;
    value?: string;
    rows?: number;
    maxlength?: number;
    placeholder?: string;
    disabled?: boolean;
    oninput?: (event: Event) => void;
    onfocus?: (event: FocusEvent) => void;
    onblur?: (event: FocusEvent) => void;
  }

  let {
    id,
    name,
    value = $bindable(""),
    rows = 3,
    maxlength,
    placeholder,
    disabled = false,
    oninput,
    onfocus,
    onblur,
  }: Props = $props();
</script>

<Bits.Root
  {id}
  {name}
  {rows}
  {maxlength}
  {placeholder}
  {disabled}
  bind:value
  {oninput}
  {onfocus}
  {onblur}
  class="w-full rounded-xl border border-black/10 bg-white px-3.5 py-3 text-[15px] leading-relaxed text-ink"
/>
