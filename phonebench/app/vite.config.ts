import { svelte } from "@sveltejs/vite-plugin-svelte";
import tailwindcss from "@tailwindcss/vite";
import { defineConfig } from "vite-plus";

export default defineConfig({
  base: "./",
  plugins: [tailwindcss(), svelte()],
  worker: { format: "es" },
  optimizeDeps: { exclude: ["onnxruntime-web", "phonebench-core"] },
  build: { target: "es2023" },
  server: { fs: { allow: ["../.."] } },
});
