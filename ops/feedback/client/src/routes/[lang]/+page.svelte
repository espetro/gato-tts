<script lang="ts">
  import FeedbackApp from "$lib/components/FeedbackApp.svelte";
  import { createT } from "$lib/i18n";
  import type { Clip, DemoLanguage, FeedbackConfig } from "$lib/types";

  let {
    data,
  }: {
    data: {
      locale: string;
      lang: string;
      languages: DemoLanguage[];
      langInfo: DemoLanguage;
      clips: Clip[];
      config: FeedbackConfig;
    };
  } = $props();
  const t = $derived(createT(data.locale));
</script>

<FeedbackApp lang={data.lang} languages={data.languages} langInfo={data.langInfo} clips={data.clips} config={data.config} {t} />
