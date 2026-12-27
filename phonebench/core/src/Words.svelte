<script lang="ts">
  import { hasLetter } from "./ipa.ts";
  import type { Item, Mark } from "./sheet.ts";
  let { item, mark, open, onopen }: { item: Item; mark: Mark; open: number | undefined; onopen: (word: number) => void } = $props();
</script>

<div class="ipa flex flex-wrap gap-1.5 text-xl" dir="ltr">
  {#each item.ipa.split(" ") as shown, i (i)}
    {const now = $derived(mark.words[i])}
    {#if !hasLetter(shown) && now === undefined}
      <span class="self-center opacity-60">{shown}</span>
    {:else}
      <button type="button" onclick={() => onopen(i)} aria-pressed={open === i} aria-label={now === "" ? `${shown}, removed` : (now ?? shown)}
        class="rounded-field min-h-11 border px-2.5 py-1 {open === i ? 'border-primary outline-primary outline-2' : 'border-base-300'} {now === undefined ? '' : 'bg-warning/25'} {now === '' ? 'line-through opacity-70' : ''}">{now || shown}</button>
    {/if}
  {/each}
</div>
