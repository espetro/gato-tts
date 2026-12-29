import { mount } from "svelte";
import App from "./App.svelte";
import "@fontsource-variable/host-grotesk";
import "./app.css";

const app = mount(App, {
  target: document.getElementById("app")!,
});

export default app;
