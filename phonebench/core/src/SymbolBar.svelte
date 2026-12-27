<script lang="ts">
  import { standing } from "./ipa.ts";
  type Props = { symbols: string[]; hints: Record<string, string>; used: Set<string>; editing: boolean; onpick: (symbol: string) => void };
  let { symbols, hints, used, editing, onpick }: Props = $props();
</script>

<!-- Stays in view beside the sentences. Buttons keep the focus, and with it the cursor, in the field of the editor. -->
<aside aria-label="Sound symbols" class="border-base-300 bg-base-200 fixed inset-y-0 end-0 z-20 w-14 overflow-y-auto overscroll-contain border-s lg:w-64">
  <p class="bg-base-200 sticky top-0 z-10 px-1 py-2 text-center text-xs font-semibold lg:px-3 lg:text-start">{editing ? "Add" : "Hear"}<span class="hidden lg:inline">{editing ? " a sound to the word" : " a sound"}</span></p>
  <ul class="pb-24">
    {#each symbols as s (s)}
      <li>
        <button type="button" onpointerdown={(e) => e.preventDefault()} onclick={() => onpick(s)} aria-label="{s} {hints[s] ?? ''}"
          class="hover:bg-base-300 flex min-h-11 w-full items-center gap-3 px-1 lg:px-3 {used.has(s) ? 'bg-primary/15 font-semibold' : ''}">
          <span class="ipa w-full text-center text-xl lg:w-8 lg:shrink-0">{standing(s)}</span>
          <span class="hidden text-start text-sm lg:inline">{hints[s] ?? ""}</span>
        </button>
      </li>
    {/each}
  </ul>
</aside>
