import adapter from "@sveltejs/adapter-node";
import { vitePreprocess } from "@sveltejs/vite-plugin-svelte";
import type { Config } from "@sveltejs/kit";

const config: Config = {
  preprocess: vitePreprocess(),
  kit: {
    adapter: adapter(),
    // Nested routes like /tts/ca must load /tts/_app/..., not ./_app.
    // The public hostname is research.illo.fyi; this app lives under /tts so
    // other research sites can share the same host later.
    paths: { relative: false, base: "/tts" },
  },
};

export default config;
