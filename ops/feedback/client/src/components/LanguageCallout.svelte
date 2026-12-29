<script lang="ts">
  interface LanguageOption {
    code: string;
    name: string;
  }

  interface Props {
    current: string;
    currentName: string;
    languages: LanguageOption[];
    callout: string;
    switchLabel: string;
    ariaLabel: string;
  }

  let { current, currentName, languages, callout, switchLabel, ariaLabel }: Props = $props();

  function switchLanguage(event: Event) {
    const value = (event.currentTarget as HTMLSelectElement).value;
    if (value && value !== current) location.href = `/${value}`;
  }
</script>

<div class="callout" role="note" aria-label={ariaLabel}>
  <strong>{callout}</strong>
  <span>{currentName}</span>
  <label>
    <span class="fineprint">{switchLabel}</span>
    <select aria-label={ariaLabel} value={current} onchange={switchLanguage}>
      {#each languages as lang (lang.code)}
        <option value={lang.code} selected={lang.code === current}>{lang.name}</option>
      {/each}
    </select>
  </label>
</div>
