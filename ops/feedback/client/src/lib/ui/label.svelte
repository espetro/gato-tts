<script lang="ts">
  import { Label as Bits } from "bits-ui";
  import type { Snippet } from "svelte";

  interface Props {
    for?: string;
    class?: string;
    children: Snippet;
  }

  let { for: htmlFor, class: className = "", children }: Props = $props();
</script>

<Bits.Root
  for={htmlFor}
  class={`m-0 block text-[15px] font-semibold tracking-tight text-ink ${className}`}
>
  {@render children()}
</Bits.Root>
