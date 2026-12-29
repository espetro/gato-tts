import { svelte } from "@sveltejs/vite-plugin-svelte";
import { defineConfig } from "vite";

const worker = "http://127.0.0.1:8787";

export default defineConfig({
  plugins: [svelte()],
  base: "/",
  publicDir: false,
  build: {
    outDir: "../public",
    emptyOutDir: false,
    assetsDir: "assets",
    rollupOptions: {
      input: "index.html",
    },
  },
  server: {
    proxy: {
      "/api": worker,
      "/feedback-config.json": worker,
      "/clips": worker,
      "/vendor": worker,
    },
  },
});
