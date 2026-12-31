<script lang="ts">
  import { base } from "$app/paths";
  import Callout from "$lib/ui/callout.svelte";
  import Label from "$lib/ui/label.svelte";
  import Select from "$lib/ui/select.svelte";

  interface LanguageOption {
    code: string;
    name: string;
  }

  interface Props {
    current: string;
    languages: LanguageOption[];
    callout: string;
    body: string;
    switchLabel: string;
    ariaLabel: string;
  }

  let { current, languages, callout, body, switchLabel, ariaLabel }: Props = $props();
</script>

<Callout tone="info" title={callout} class="mb-5">
  <p class="m-0 leading-[1.5]">{body}</p>
  <Label class="mt-3.5 mb-2 text-[13px] font-semibold" for="language-switch">{switchLabel}</Label>
  <Select
    id="language-switch"
    items={languages.map((lang) => ({ value: lang.code, label: lang.name }))}
    value={current}
    {ariaLabel}
    onValueChange={(value) => {
      if (value && value !== current) location.href = `${base}/${value}`;
    }}
  />
</Callout>
