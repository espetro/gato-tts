<script lang="ts">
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
  <button
    type="button"
    class="play-button"
    class:playing
    aria-pressed={playing}
    aria-label={ariaLabel}
    {disabled}
    onclick={toggle}
  >
    <span class="play-icon" aria-hidden="true">{playing ? "■" : "▶"}</span>
    <span>{playing ? stopLabel : playLabel}</span>
  </button>
  <audio
    bind:this={audio}
    {src}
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
    display: grid;
    gap: 10px;
  }
  .play-button {
    display: flex;
    align-items: center;
    justify-content: center;
    gap: 10px;
    width: 100%;
    min-height: 64px;
    border: 1px solid var(--line);
    border-radius: var(--radius-md);
    color: var(--ink);
    background: var(--surface);
    font: inherit;
    font-weight: 700;
    cursor: pointer;
    transition: border-color 160ms ease, background 160ms ease, transform 160ms var(--ease-spring);
  }
  .play-button:hover:not(:disabled) {
    border-color: var(--accent);
    background: var(--accent-soft);
  }
  .play-button:active:not(:disabled) {
    transform: scale(0.99);
  }
  .play-button:disabled {
    opacity: 0.55;
    cursor: not-allowed;
  }
  .play-button.playing {
    border-color: var(--accent);
    color: var(--accent-dark);
    background: var(--accent-soft);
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
    width: 100%;
    height: 40px;
  }
</style>
