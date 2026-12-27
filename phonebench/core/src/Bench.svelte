<script lang="ts">
  import type { Snippet } from "svelte";
  import Callout from "./Callout.svelte";
  import { alone, standing } from "./ipa.ts";
  import type { Session } from "./session.svelte.ts";
  import { spoken } from "./sheet.ts";
  import SymbolBar from "./SymbolBar.svelte";
  import type { Voice } from "./voice.ts";
  import WordEditor from "./WordEditor.svelte";
  import Words from "./Words.svelte";

  type Props = { session: Session; voice: Voice; name: string; dialect: string; hints: Record<string, string>; spell: (text: string) => string; onleave: () => void; end: Snippet };
  let { session, voice, name, dialect, hints, spell, onleave, end }: Props = $props();

  const SLOW = 0.7, WORD = 0.85;
  let open = $state<number>(), editor = $state<WordEditor>(), help = $state(true), picked = $state<string>(), trouble = $state(""), loading = $state(true);
  const item = $derived(session.item), mark = $derived(item && session.mark(item)), count = $derived(session.sheet.items.length);
  const line = $derived(item ? spoken(item, mark) : "");

  const say = (ipa: string, speed = 1) => {
    if (ipa) voice.say(ipa, { speed }).then(() => { trouble = ""; }, (e: unknown) => { trouble = e instanceof Error ? e.message : String(e); });
  };
  const hear = () => say(line);
  const go = (at: number) => { open = undefined; picked = undefined; session.go(at); hear(); };
  const close = (how: "done" | "skipped") => { open = undefined; picked = undefined; help = false; session.close(how); if (session.item) hear(); else voice.stop(); };
  const pick = (symbol: string) => {
    picked = symbol;
    if (editor) editor.insert(symbol);
    else say(alone(symbol), WORD);
  };
  const keys = (e: KeyboardEvent) => {
    if (!item || e.metaKey || e.ctrlKey || e.altKey || (e.target as Element).closest("input, textarea, button, a, summary")) return;
    if (e.key === "Enter") close("done");
    else if (e.key === " ") hear();
    else return;
    e.preventDefault();
  };

  $effect(() => { voice.ready.then(() => { loading = false; }, (e: unknown) => { loading = false; trouble = e instanceof Error ? e.message : String(e); }); });
  // The next sentence is made while this one is read, so it plays at once.
  $effect(() => {
    const next = session.sheet.items[session.at + 1];
    if (next) voice.prepare(spoken(next, session.mark(next)));
    if (line) voice.prepare(line); // asked for last, so it is made first
  });
</script>

<svelte:window onkeydown={keys} />

<SymbolBar symbols={session.sheet.symbols} {hints} used={new Set(line)} editing={open !== undefined} onpick={pick} />

<div class="me-14 pb-32 lg:me-64">
  <header class="border-base-300 bg-base-100 sticky top-0 z-10 border-b px-4 py-2">
    <div class="mx-auto flex max-w-2xl items-center gap-2">
      <button type="button" class="btn btn-ghost btn-sm -ms-3" onclick={onleave} aria-label="All languages">←</button>
      <h1 class="font-semibold">{name}</h1>
      <span class="ms-auto text-sm tabular-nums">{session.closed} of {count}</span>
      <button type="button" class="btn btn-circle btn-ghost btn-sm" aria-label="Help" aria-expanded={help} onclick={() => { help = !help; }}>?</button>
    </div>
    <progress class="progress progress-primary mx-auto block max-w-2xl" value={session.closed} max={count} aria-label="Sentences done"></progress>
  </header>

  <main class="mx-auto flex max-w-2xl flex-col gap-4 px-4 py-4">
    {#if help && item}
      <Callout kind="help" title={session.sheet.round > 1 ? "Second look" : "How it works"} onclose={() => { help = false; }}>
        <ul class="list-disc ps-4">
          <li>Listen. Is every word right?</li>
          <li>Tap a wrong word to correct it.</li>
          <li>Some mistakes are ours, on purpose. Mind the word endings.</li>
        </ul>
        <p class="mt-1">Variety: {dialect}. Other ways to say it are fine if they are normal there.</p>
      </Callout>
    {/if}
    {#if loading}<Callout kind="info"><span class="loading loading-dots loading-xs align-middle"></span> Loading the voice. Only slow the first time.</Callout>{/if}
    {#if trouble}<Callout kind="error" title="No sound">{trouble}</Callout>{/if}
    {#if !session.saved}<Callout kind="warn">This browser keeps nothing. Do not close the page before you save.</Callout>{/if}

    {#if item && mark}
      {#key item.id}
        <p class="text-2xl leading-snug font-semibold text-balance" lang={session.sheet.language} dir="auto">{item.text}</p>
        <div class="flex gap-2">
          <button type="button" class="btn btn-primary" onclick={hear}>▶ Listen</button>
          <button type="button" class="btn" onclick={() => say(line, SLOW)}>▶ Slowly</button>
        </div>
        <Words {item} {mark} {open} onopen={(i) => { open = open === i ? undefined : i; if (open !== undefined) say(mark.words[i] ?? item.ipa.split(" ")[i]!, WORD); }} />
        {#if picked}<p class="text-sm" role="status"><span class="ipa text-lg font-semibold">{standing(picked)}</span> {hints[picked] ?? ""}</p>{/if}
        {#if open !== undefined}
          {const word = $derived(open)}
          {#key word}
            <WordEditor bind:this={editor} shown={item.ipa.split(" ")[word]!} now={mark.words[word]} symbols={session.sheet.symbols} {spell}
              onchange={(ipa) => session.correct(item, word, ipa)} onhear={(ipa) => say(ipa, WORD)} onclose={() => { open = undefined; hear(); }} />
          {/key}
        {/if}
      {/key}
    {:else}
      {@render end()}
    {/if}
  </main>
</div>

{#if item}
  <nav aria-label="Sentences" class="border-base-300 bg-base-100 fixed start-0 end-14 bottom-0 z-10 border-t px-4 py-3 lg:end-64">
    <div class="mx-auto flex max-w-2xl gap-2">
      <button type="button" class="btn" disabled={session.at === 0} onclick={() => go(session.at - 1)}>Back</button>
      <button type="button" class="btn" title="Nobody would say this sentence" onclick={() => close("skipped")}>Skip</button>
      <button type="button" class="btn btn-primary flex-1 whitespace-nowrap" onclick={() => close("done")}>Right, next</button>
    </div>
  </nav>
{/if}
