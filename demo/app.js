const $ = (id) => document.getElementById(id);
const theme = new URLSearchParams(location.search).get("__theme");
if (theme === "light" || theme === "dark") document.documentElement.dataset.theme = theme;

const languages = await (await fetch("languages.json")).json();
const worker = new Worker("worker.js", { type: "module" });
const ready = new Set();
let request = 0, busy = false, samples = null;

const current = () => languages.find((l) => l.code === $("language").value);

function element(tag, props = {}, ...children) {
  const node = Object.assign(document.createElement(tag), props);
  node.append(...children);
  return node;
}

const link = (lang) => element("a", { href: `https://huggingface.co/${lang.repo}`, target: "_blank", rel: "noopener" }, lang.name);

function toast(kind, message) {
  const close = element("button", { type: "button", textContent: "×", ariaLabel: "Close" });
  const node = element("div", { className: `toast ${kind.toLowerCase()}`, role: "alert" },
    element("strong", {}, kind), close, element("span", {}, message));
  close.onclick = () => node.remove();
  $("toasts").append(node);
  setTimeout(() => node.remove(), 8000);
}

function refresh() {
  $("speak").disabled = busy || !ready.has(current().code);
  $("speak").textContent = busy ? "Speaking…" : "Speak";
  $("loading").hidden = ready.has(current().code);
}

function load() {
  const lang = current();
  $("loading-text").textContent = `Loading the ${lang.name} voice…`;
  $("progress").removeAttribute("value");
  if (!ready.has(lang.code)) worker.postMessage({ type: "load", lang });
  refresh();
}

function clearOutput() {
  samples = null;
  $("audio").removeAttribute("src");
  $("audio").load();
  $("download").hidden = true;
  $("info").textContent = "";
  $("phonemes").value = "";
  draw();
}

function pickLanguage() {
  request++; // a result for the old language is no longer wanted
  busy = false;
  const examples = current().examples;
  $("text").value = examples[0];
  $("examples").replaceChildren(...examples.map((sentence) =>
    element("button", { type: "button", className: "example", onclick: () => { $("text").value = sentence; } }, sentence)));
  clearOutput();
  load();
}

// The waveform above the player: one bar per slice, as loud as its loudest sample.
function draw() {
  const canvas = $("wave"), scale = devicePixelRatio || 1;
  canvas.width = canvas.clientWidth * scale;
  canvas.height = canvas.clientHeight * scale;
  const g = canvas.getContext("2d"), step = 5 * scale;
  g.fillStyle = "#9ca3af";
  const bars = Math.floor(canvas.width / step);
  let top = 1;
  for (const v of samples ?? []) top = Math.max(top, Math.abs(v));
  for (let i = 0; i < bars && samples; i++) {
    let peak = 0;
    for (let j = Math.floor((i * samples.length) / bars); j < ((i + 1) * samples.length) / bars; j++) peak = Math.max(peak, Math.abs(samples[j]));
    const height = Math.max(2 * scale, (peak / top) * canvas.height);
    g.fillRect(i * step, (canvas.height - height) / 2, 2 * scale, height);
  }
}

function wav(data, rate) {
  const header = new DataView(new ArrayBuffer(44));
  const tag = (at, s) => [...s].forEach((c, i) => header.setUint8(at + i, c.charCodeAt(0)));
  tag(0, "RIFF"); header.setUint32(4, 36 + data.byteLength, true); tag(8, "WAVE");
  tag(12, "fmt "); header.setUint32(16, 16, true); header.setUint16(20, 1, true); header.setUint16(22, 1, true);
  header.setUint32(24, rate, true); header.setUint32(28, rate * 2, true); header.setUint16(32, 2, true); header.setUint16(34, 16, true);
  tag(36, "data"); header.setUint32(40, data.byteLength, true);
  return new Blob([header, data], { type: "audio/wav" });
}

worker.onmessage = ({ data }) => {
  const mine = data.code === current().code;
  if (data.type === "progress" && mine) {
    $("progress").value = data.percent;
    $("loading-text").textContent = `Loading the ${current().name} voice… ${data.percent}%`;
  } else if (data.type === "ready") {
    ready.add(data.code);
    refresh();
  } else if (data.type === "failed" && mine) {
    $("loading-text").textContent = `The ${current().name} voice did not load. Reload the page to try again.`;
    $("progress").value = 0;
    toast("Error", `Could not load the voice: ${data.message}. Check your connection.`);
  } else if (data.type === "result" && data.id === request) {
    busy = false;
    refresh();
    if (data.error) return toast("Error", data.error);
    if (data.warning) toast("Warning", data.warning);
    samples = data.samples;
    URL.revokeObjectURL($("download").href);
    $("audio").src = $("download").href = URL.createObjectURL(wav(samples, data.rate));
    $("download").hidden = false;
    $("info").textContent = `${(samples.length / data.rate).toFixed(1)} s of audio, made in ${data.took.toFixed(2)} s.`;
    $("phonemes").value = data.ipa;
    draw();
  }
};
worker.onerror = (event) => toast("Error", `The speech engine did not start: ${event.message ?? "unknown error"}`);

$("form").onsubmit = (event) => {
  event.preventDefault();
  busy = true;
  $("info").textContent = "";
  refresh();
  worker.postMessage({
    type: "speak", id: ++request, lang: current(), text: $("text").value,
    voice: document.querySelector("[name=voice]:checked").value, speed: Number($("speed").value),
  });
};

const setSpeed = (value) => {
  $("speed").value = value; // the range input clamps to 0.5 to 2
  $("speed-number").value = Number($("speed").value);
  $("speed").style.setProperty("--fill", `${((Number($("speed").value) - 0.5) / 1.5) * 100}%`);
};
$("speed").oninput = () => setSpeed($("speed").value);
$("speed-number").onchange = () => setSpeed($("speed-number").value || 1);
$("speed-reset").onclick = () => setSpeed(1);
addEventListener("resize", draw);

$("language").replaceChildren(...languages.map((l) => new Option(l.name, l.code)));
$("language").value = languages[0].code;
$("language").onchange = pickLanguage;
$("results").replaceChildren(...languages.map((l) => element("tr", {}, element("td", {}, link(l)),
  ...["human", "female", "male", "piper"].map((k) => element("td", {}, l.wer[k] ?? "none")))));
$("problems").replaceChildren(...languages.map((l) => element("li", {}, link(l), `: ${l.problems}`)));
pickLanguage();
