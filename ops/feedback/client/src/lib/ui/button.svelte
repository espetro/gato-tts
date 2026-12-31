<script lang="ts">
  import { Button as Bits } from "bits-ui";
  import type { Snippet } from "svelte";

  interface Props {
    variant?: "primary" | "secondary";
    type?: "button" | "submit";
    disabled?: boolean;
    href?: string;
    class?: string;
    children: Snippet;
    onclick?: (event: MouseEvent) => void;
    "aria-label"?: string;
    "aria-pressed"?: boolean | "true" | "false";
  }

  let {
    variant = "primary",
    type = "button",
    disabled = false,
    href,
    class: className = "",
    children,
    onclick,
    "aria-label": ariaLabel,
    "aria-pressed": ariaPressed,
  }: Props = $props();

  const styles = {
    primary:
      "inline-flex min-h-12 items-center justify-center rounded-full border border-transparent bg-accent px-6 py-3 font-semibold tracking-tight text-white shadow-[0_10px_24px_#ff6b6b2e] transition duration-200 ease-out hover:-translate-y-px hover:bg-accent-dark active:scale-[0.98] disabled:cursor-not-allowed disabled:opacity-50 disabled:hover:translate-y-0",
    secondary:
      "inline-flex min-h-12 items-center justify-center rounded-full border border-black/10 bg-white px-5 py-3 font-semibold tracking-tight text-ink transition duration-200 ease-out hover:-translate-y-px hover:bg-elevated active:scale-[0.98] disabled:cursor-not-allowed disabled:opacity-50 disabled:hover:translate-y-0",
  };
  const classList = $derived(`${styles[variant]} ${className}`);
</script>

{#if href}
  <Bits.Root class={classList} {href} {disabled} {onclick} aria-label={ariaLabel} aria-pressed={ariaPressed}>
    {@render children()}
  </Bits.Root>
{:else}
  <Bits.Root class={classList} {type} {disabled} {onclick} aria-label={ariaLabel} aria-pressed={ariaPressed}>
    {@render children()}
  </Bits.Root>
{/if}
