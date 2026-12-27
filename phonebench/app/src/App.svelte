<script lang="ts">
  import { Bench, Callout, ENOUGH, Session, makeSheet, settle, toFile } from "phonebench-core";
  import { loadIndex, loadLanguage, type Index, type Language, type Loaded } from "./data.ts";

  type Place = { language: Language; loaded: Loaded; session: Session };
  let index = $state.raw<Index>(), place = $state.raw<Place>(), opening = $state(""), trouble = $state("");

  const fail = (e: unknown) => { trouble = e instanceof Error ? e.message : String(e); };
  const progress = (language: Language) => Session.open(language.id, localStorage);

  const start = (language: Language, loaded: Loaded, before = loaded.before ?? undefined, round = before ? 2 : 1) => {
    const sheet = makeSheet({ language: language.id, pack: language.pack, sentences: loaded.sentences, read: (t) => loaded.g2p.ipa(t), before, round });
    const session = new Session(sheet, localStorage);
    session.keep();
    return session;
  };
  const open = async () => {
    const id = location.hash.slice(1), language = index?.languages.find((l) => l.id === id);
    if (place?.language.id === id) return;
    place?.loaded.voice.close();
    place = undefined;
    trouble = "";
    opening = language ? id : "";
    if (!language) return;
    try {
      const loaded = await loadLanguage(language);
      if (location.hash.slice(1) !== id) return loaded.voice.close();
      place = { language, loaded, session: progress(language) ?? start(language, loaded) };
    } catch (e) { fail(e); }
    opening = "";
  };
  const again = (p: Place) => {
    // Only for sentences that are done: the others were skipped because nobody would say them.
    place = { ...p, session: start(p.language, p.loaded, settle(p.session.sheet, p.session.marks).readings, p.session.sheet.round + 1) };
  };
  const save = ({ language, session }: Place) => {
    const url = URL.createObjectURL(new Blob([toFile(session.sheet, session.marks, session.note)], { type: "text/tab-separated-values" }));
    Object.assign(document.createElement("a"), { href: url, download: `${language.id}-benchmark.tsv` }).click();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
  };

  loadIndex().then((i) => { index = i; return open(); }).catch(fail);
</script>

<svelte:window onhashchange={open} />

{#if place}
  {const p = $derived(place)}
  {#key p.session}
    <Bench session={p.session} voice={p.loaded.voice} name={p.language.name} dialect={p.language.dialect} hints={index?.hints ?? {}} spell={(t) => p.loaded.g2p.ipa(t)} onleave={() => { location.hash = ""; }}>
      {#snippet end()}
        {const result = $derived(settle(p.session.sheet, p.session.marks))}
        {const enough = $derived(result.planted > 0 && result.found >= ENOUGH * result.planted)}
        <h2 class="text-2xl font-semibold">{p.session.finished ? "All done" : "Not finished yet"}</h2>
        {#if !p.session.finished}
          <Callout kind="info">{p.session.sheet.items.length - p.session.closed} sentences are still open.</Callout>
        {:else if enough}
          <Callout kind="success" title="You found {result.found} of our {result.planted} mistakes">Save your answers. They can be used.</Callout>
        {:else}
          <Callout kind="warn" title="You found {result.found} of our {result.planted} mistakes">We need three in four. Save, then take a second look: your corrections stay, and the mistakes are new.</Callout>
        {/if}
        {#if p.session.finished && result.missed.length}
          <section class="flex flex-col gap-2">
            <h3 class="font-semibold">The ones you missed</h3>
            {#each result.missed as item (item.id)}
              {const m = $derived(item.planted!)}
              <div class="border-base-300 flex flex-wrap items-center gap-2 border-b pb-2">
                <p class="w-full text-sm" lang={p.language.id}>{item.text}</p>
                <button type="button" class="btn btn-sm" onclick={() => p.loaded.voice.say(m.shown, { speed: 0.85 }).catch(fail)}>▶ ours <span class="ipa">{m.shown}</span></button>
                <button type="button" class="btn btn-sm" onclick={() => p.loaded.voice.say(m.right, { speed: 0.85 }).catch(fail)}>▶ right <span class="ipa">{m.right}</span></button>
              </div>
            {/each}
          </section>
        {/if}
        <label class="flex flex-col gap-1 text-sm font-semibold">Anything else?
          <textarea class="textarea w-full text-base font-normal" rows="3" placeholder="Your region, sentences that sound odd" bind:value={p.session.note} oninput={() => p.session.keep()}></textarea>
        </label>
        <div class="flex flex-wrap gap-2">
          <button type="button" class="btn btn-primary" onclick={() => save(p)}>Save answers</button>
          {#if p.session.finished && !enough}<button type="button" class="btn" onclick={() => again(p)}>Second look</button>{/if}
          <button type="button" class="btn btn-ghost" onclick={() => p.session.go(0)}>Check my answers</button>
        </div>
      {/snippet}
    </Bench>
  {/key}
{:else}
  <main class="mx-auto flex min-h-dvh max-w-xl flex-col gap-4 px-4 py-8">
    <h1 class="text-3xl font-semibold">Phonebench</h1>
    <p>Help a program read your language aloud. You listen to 40 sentences and correct the wrong words.</p>
    {#if trouble}<Callout kind="error" title="That did not work">{trouble}</Callout>{/if}
    {#if index && !opening}
      <ul class="flex flex-col gap-2">
        {#each index.languages as l (l.id)}
          {const s = $derived(progress(l))}
          <li>
            <a href="#{l.id}" class="border-base-300 hover:bg-base-200 rounded-box flex min-h-14 items-center gap-3 border px-4 py-2">
              <span><span class="font-semibold">{l.name}</span><br /><span class="text-sm">{l.dialect}</span></span>
              <span class="ms-auto text-end text-sm tabular-nums">{s?.finished ? "Done" : s ? `${s.closed} of ${s.sheet.items.length}` : l.again ? "Second look" : ""}</span>
            </a>
          </li>
        {/each}
      </ul>
      <Callout kind="info">Everything runs in this browser. Your answers stay here until you save them to a file.</Callout>
    {:else if !trouble}
      <p role="status"><span class="loading loading-dots loading-sm align-middle"></span> Loading</p>
    {/if}
    <footer class="mt-auto pt-6 text-sm">Voices: Kitten TTS 2 (Apache-2.0), Catalan by this project.</footer>
  </main>
{/if}
