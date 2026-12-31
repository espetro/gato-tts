<script lang="ts">
  import Landing from "$lib/components/Landing.svelte";
  import { createT } from "$lib/i18n";
  import type { DemoLanguage, FeedbackConfig } from "$lib/types";

  let {
    data,
  }: {
    data: {
      locale: string;
      languages: DemoLanguage[];
      suggested?: string;
      config: FeedbackConfig;
    };
  } = $props();
  const t = $derived(createT(data.locale));
</script>

<Landing languages={data.languages} suggested={data.suggested} uiLang={data.locale} {t} />
