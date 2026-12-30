<script lang="ts">
  import Landing from "$lib/components/Landing.svelte";
  import { createT } from "$lib/i18n";

  let { data } = $props();
  const t = $derived(createT(data.locale));
</script>

<Landing languages={data.languages} counts={data.counts} suggested={data.suggested} {t} />
