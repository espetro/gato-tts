<script lang="ts">
  import Button from "$lib/ui/button.svelte";

  interface Props {
    src?: string | null;
    playLabel: string;
    stopLabel: string;
    ariaLabel: string;
    autoplay?: boolean;
    disabled?: boolean;
    onplay?: () => void;
    onended?: () => void;
  }

  let {
    src = null,
    playLabel,
    stopLabel,
    ariaLabel,
    autoplay = false,
    disabled = false,
    onplay,
    onended,
  }: Props = $props();

  let audio: HTMLAudioElement | undefined = $state();
  let playing = $state(false);

  $effect(() => {
    if (autoplay && src && audio) {
      void audio.play().catch(() => {});
    }
  });

  function toggle() {
    if (!audio || disabled) return;
    if (audio.paused) void audio.play().catch(() => {});
    else audio.pause();
  }
</script>

<div class="clip-player">
  <Button
    type="button"
    variant="secondary"
    class={`play-button min-h-16 w-full gap-2.5 ${playing ? "playing border-accent bg-accent-soft text-accent-dark" : ""}`}
    aria-pressed={playing}
    aria-label={ariaLabel}
    {disabled}
    onclick={toggle}
  >
    <span class="play-icon" aria-hidden="true">{playing ? "■" : "▶"}</span>
    <span>{playing ? stopLabel : playLabel}</span>
  </Button>
  <audio
    bind:this={audio}
    {src}
    class="sr-only"
    preload="auto"
    onplay={() => {
      playing = true;
      onplay?.();
    }}
    onended={() => {
      playing = false;
      onended?.();
    }}
    onpause={() => {
      playing = false;
    }}
  ></audio>
</div>

<style>
  .clip-player {
    position: relative;
    display: grid;
    gap: 10px;
  }
  .play-icon {
    display: grid;
    place-items: center;
    width: 34px;
    height: 34px;
    border-radius: 999px;
    color: #fff;
    background: var(--accent);
    font-size: 14px;
  }
  audio {
    position: absolute;
    width: 1px;
    height: 1px;
    overflow: hidden;
    clip: rect(0 0 0 0);
  }
</style>
