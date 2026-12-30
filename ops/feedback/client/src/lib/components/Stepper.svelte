<script lang="ts">
  interface Step {
    id: string;
    label: string;
    current: boolean;
    done: boolean;
    enabled: boolean;
  }

  interface Props {
    steps: Step[];
    onselect: (id: string) => void;
    ariaLabel: string;
  }

  let { steps, onselect, ariaLabel }: Props = $props();
</script>

<ol class="soundline" aria-label={ariaLabel}>
  {#each steps as step (step.id)}
    <li class:active={step.current} class:done={step.done && !step.current}>
      {#if step.enabled}
        <button type="button" onclick={() => onselect(step.id)}>{step.label}</button>
      {:else}
        <span aria-hidden="true"></span>
        <span>{step.label}</span>
      {/if}
    </li>
  {/each}
</ol>
