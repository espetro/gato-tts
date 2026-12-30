<script lang="ts">
  import FeedbackApp from "$lib/components/FeedbackApp.svelte";
  import { createT } from "$lib/i18n";

  let { data } = $props();
  const t = $derived(createT(data.locale));
</script>

<FeedbackApp lang={data.lang} languages={data.languages} langInfo={data.langInfo} clips={data.clips} config={data.config} {t} />
