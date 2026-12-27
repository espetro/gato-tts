<script lang="ts">
  import { untrack } from "svelte";
  import Callout from "./Callout.svelte";
  import { clean } from "./ipa.ts";
  type Props = { shown: string; now: string | undefined; symbols: string[]; spell: (text: string) => string; onchange: (ipa: string | undefined) => void; onhear: (ipa: string) => void; onclose: () => void };
  let { shown, now, symbols, spell, onchange, onhear, onclose }: Props = $props();

  let value = $state(untrack(() => now ?? shown)), plain = $state(""), field: HTMLInputElement;
  const word = $derived(clean(value));
  const unknown = $derived([...new Set(word)].filter((c) => /[\p{L}\p{M}]/u.test(c) && !symbols.includes(c)));

  const put = (ipa: string, hear = true) => {
    value = ipa;
    onchange(clean(ipa));
    if (hear && clean(ipa)) onhear(clean(ipa));
  };
  /** Adds a symbol where the cursor is. */
  export const insert = (symbol: string) => {
    const at = field.selectionStart ?? value.length, end = field.selectionEnd ?? at;
    put(value.slice(0, at) + symbol + value.slice(end));
    requestAnimationFrame(() => field.setSelectionRange(at + symbol.length, at + symbol.length));
  };
  const find = (e: SubmitEvent) => {
    e.preventDefault();
    if (plain.trim()) put(spell(plain.trim()));
  };
</script>

<section aria-label="Correct a word" class="card border-base-300 bg-base-100 border">
  <div class="card-body gap-3 p-4">
    <form onsubmit={find}>
      <label class="text-sm font-semibold" for="plain">Type how you say it</label>
      <div class="join mt-1 w-full">
        <input id="plain" class="input join-item w-full text-base" bind:value={plain} placeholder="twenty" autocomplete="off" autocapitalize="off" spellcheck="false" />
        <button class="btn btn-primary join-item">Use</button>
      </div>
    </form>
    <div>
      <label class="text-sm font-semibold" for="sounds">Or change the sounds</label>
      <input id="sounds" class="ipa input mt-1 w-full text-xl" dir="ltr" bind:this={field} {value} autocomplete="off" autocapitalize="off" spellcheck="false"
        oninput={(e) => put(e.currentTarget.value, false)} onkeydown={(e) => { if (e.key === "Enter") onclose(); }} />
    </div>
    {#if unknown.length}
      <Callout kind="warn">No sound {unknown.join(" ")} in this language. Pick one from the bar.</Callout>
    {:else if !word}
      <Callout kind="info">This word is removed.</Callout>
    {/if}
    <div class="flex flex-wrap gap-2">
      <button type="button" class="btn btn-sm" disabled={!word} onclick={() => onhear(word)}>▶ Word</button>
      <button type="button" class="btn btn-sm" onclick={() => put("")}>Remove</button>
      <button type="button" class="btn btn-sm" disabled={now === undefined} onclick={() => { value = shown; onchange(undefined); onhear(clean(shown)); }}>Undo</button>
      <button type="button" class="btn btn-sm btn-primary ms-auto" onclick={onclose}>Close</button>
    </div>
  </div>
</section>
