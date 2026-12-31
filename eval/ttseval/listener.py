"""The paired listener-preference instrument.

Every naturalness number in this project is a proxy, and the proxies are
close to chance on clean synthetic speech. The shipping gate is a human
listener preferring the candidate over the currently released pack, in at
least two of the three gating languages, with the interval reported.

This module builds the instrument that produces that measurement. It is
paired A/B preference rather than MOS, because the listener pool is
acquaintances and a rating scale does not survive a five-minute session,
while "which one sounds better" does.

Three properties are deliberate.

The session is short: twenty pairs, one language per listener, and only
their own language. A listener hears the same sentence twice and picks one.
There is no scale to learn and no instruction beyond "which sounds better".

Every response is stored with the hash of both clips, so a later panel can
re-score the same session without re-running the listening, and so a
response can be checked against the clip it was actually about.

The instrument records a preference, not a score. It never computes a
verdict on its own: the analysis is a separate step over stored responses,
because the analysis is what has to be right.

The page does not know which side is the candidate. It stores the hash of
each side it played and the side the listener picked, and the analysis
resolves that against the pair table. A listener who opens the page source
therefore learns nothing about the answer key, and a response that was
about different audio is caught rather than counted.
"""

from __future__ import annotations

import hashlib
import json
import wave
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

# A listener session is twenty pairs. The round plan fixes this so the
# session stays under five minutes.
PAIRS_PER_LISTENER = 20

# The shipping gate: the candidate wins in at least two of the three gating
# languages, with the interval reported.
GATING_LANGUAGES = ("ca", "gl", "pl")

# The choices a listener can make. A tie is a real answer.
CHOICES = ("A", "B", "tie")


def quantize(pcm: np.ndarray) -> np.ndarray:
    """The 16-bit samples a clip is delivered as.

    The listener hears a WAV file, so the WAV file is what the hash covers.
    Quantizing once, here, means the hash a clip is born with and the hash a
    verifier reads off the file are the same number.
    """
    data = np.asarray(pcm)
    if data.dtype == np.int16:
        return np.ascontiguousarray(data)
    return (np.clip(data.astype(np.float64), -1.0, 1.0) * 32767.0).round().astype(np.int16)


def clip_hash(pcm: np.ndarray, sample_rate: int) -> str:
    """The hash of a clip, so a response can be tied to the exact audio.

    The hash covers the quantized samples and the sample rate, because the
    same samples at a different rate are a different clip, and because the
    delivered artifact is a 16-bit WAV.
    """
    data = quantize(pcm)
    h = hashlib.sha256()
    h.update(str(int(sample_rate)).encode())
    h.update(str(data.shape).encode())
    h.update(np.ascontiguousarray(data).tobytes())
    return h.hexdigest()


def wav_hash(path: Path) -> str:
    """The hash of a clip read back from the file that was delivered.

    This is what a verifier runs: it re-derives the hash from the artifact
    on disk and checks it against the hash stored with the pair.
    """
    with wave.open(str(path), "rb") as w:
        rate = w.getframerate()
        frames = w.readframes(w.getnframes())
    data = np.frombuffer(frames, dtype=np.int16)
    return clip_hash(data, rate)


def wav_duration(path: Path) -> float:
    """The length of a clip in seconds, read back from the delivered file.

    The analysis needs this to judge a recorded response time against how
    long the audio could possibly take. Reading it off the delivered file
    rather than off the synthesis call keeps it honest: if the file on disk
    is not the audio that was played, the floor moves with it.
    """
    with wave.open(str(path), "rb") as w:
        return w.getnframes() / w.getframerate()


def write_wav(path: Path, pcm: np.ndarray, sample_rate: int) -> str:
    """Write a clip as a 16-bit mono WAV and return its hash.

    The hash is computed from the samples that were written, so the file on
    disk and the recorded hash cannot drift apart.
    """
    data = quantize(pcm)
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(int(sample_rate))
        w.writeframes(data.tobytes())
    return clip_hash(data, sample_rate)


@dataclass
class Pair:
    """One A/B pair: the same sentence, two clips, one choice."""

    pair_id: str
    utterance_id: str
    text: str
    baseline_hash: str
    candidate_hash: str
    # Which side is the baseline, so the instrument can randomize the order
    # without the analysis having to guess.
    baseline_side: str = "A"

    def as_dict(self) -> dict:
        return asdict(self)

    def side_hash(self, side: str) -> str:
        """The hash of the clip on the given side ("A" or "B")."""
        if side not in ("A", "B"):
            raise ValueError(f"side must be 'A' or 'B', got {side!r}")
        if self.baseline_side == side:
            return self.baseline_hash
        return self.candidate_hash

    def side_is_baseline(self, side: str) -> bool:
        return self.baseline_side == side


@dataclass
class Response:
    """One listener's answer to one pair."""

    pair_id: str
    listener_id: str
    # "A", "B" or "tie". A tie is a real answer and is counted, not dropped.
    choice: str
    # The hashes of the clips the listener was shown, copied into the
    # response so the answer stands on its own if the pair table changes.
    a_hash: str = ""
    b_hash: str = ""
    seconds: float | None = None

    def as_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, row: dict) -> "Response":
        return cls(
            pair_id=str(row.get("pair_id", "")),
            listener_id=str(row.get("listener_id", "")),
            choice=str(row.get("choice", "")),
            a_hash=str(row.get("a_hash", "")),
            b_hash=str(row.get("b_hash", "")),
            seconds=row.get("seconds"),
        )


@dataclass
class Session:
    """A listener's session: the pairs, the responses, and the metadata."""

    session_id: str
    listener_id: str
    lang: str
    pairs: list[Pair] = field(default_factory=list)
    responses: list[Response] = field(default_factory=list)
    metadata: dict = field(default_factory=dict)

    def as_dict(self) -> dict:
        return {
            "session_id": self.session_id,
            "listener_id": self.listener_id,
            "lang": self.lang,
            "pairs": [p.as_dict() for p in self.pairs],
            "responses": [r.as_dict() for r in self.responses],
            "metadata": self.metadata,
        }

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.as_dict(), indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> "Session":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(
            session_id=data["session_id"],
            listener_id=data["listener_id"],
            lang=data["lang"],
            pairs=[Pair(**p) for p in data.get("pairs", [])],
            responses=[Response.from_dict(r) for r in data.get("responses", [])],
            metadata=data.get("metadata", {}),
        )


def build_pairs(
    rows: list[tuple[str, str, np.ndarray, int, np.ndarray, int]],
    seed: int,
) -> list[Pair]:
    """Build the pair table from the synthesized clips.

    Each row is `(utterance_id, text, baseline_pcm, baseline_rate,
    candidate_pcm, candidate_rate)`. The order of each pair is randomized
    per pair and recorded, so a listener who always clicks the first button
    does not bias the result.
    """
    rng = np.random.default_rng(seed)
    out: list[Pair] = []
    for utterance_id, text, baseline_pcm, baseline_sr, candidate_pcm, candidate_sr in rows:
        side = "A" if rng.random() < 0.5 else "B"
        baseline_hash = clip_hash(baseline_pcm, baseline_sr)
        candidate_hash = clip_hash(candidate_pcm, candidate_sr)
        if baseline_hash == candidate_hash:
            # The two arms are the same audio. Every integrity check on a pair
            # is symmetric, so a null comparison passes all of them: the clip
            # matches the key, the hash matches the file, the vote resolves. It
            # only shows up as a result, where it looks like a clean panel that
            # preferred one side, and the hash guard cannot see it because it
            # compares a hash against itself. The check has to be here.
            raise ValueError(
                f"{utterance_id}: the baseline and the candidate are the same "
                f"audio ({baseline_hash[:16]}), so this pair cannot measure a "
                f"preference. Point the runner at two different packs."
            )
        out.append(
            Pair(
                pair_id=f"{utterance_id}-{seed}-{len(out):02d}",
                utterance_id=utterance_id,
                text=text,
                baseline_hash=baseline_hash,
                candidate_hash=candidate_hash,
                baseline_side=side,
            )
        )
    return out


def _json_for_html(value: object) -> str:
    """JSON that is safe to embed inside a <script> element."""
    return json.dumps(value, ensure_ascii=False).replace("</", "<\\/")


def build_page(
    pairs: list[Pair],
    lang: str,
    title: str = "Which voice sounds better?",
) -> str:
    """Build the listener page.

    The page is a single self-contained HTML file. It has to work for a
    listener who is not technical, on a phone, in five minutes, and it has to
    produce a response file that can be handed back and scored later.

    The page does not know which side is the baseline. It stores the hash of
    each side it played and the side the listener picked; the analysis
    resolves that against the pair table.
    """
    items = []
    for p in pairs:
        # The page addresses the two clips by their FILE LETTER, and the first
        # player is always the file named "A". The runner writes the file
        # letters in a fixed order, so "A" is whichever arm was randomized
        # onto that side, and the analysis resolves the letter against the
        # pair table.
        #
        # This used to address the first player by the pair's BASELINE side
        # instead of by the file letter, which meant the clip the listener
        # heard first and the clip their "First sounds better" button voted
        # for were different clips on every pair whose baseline sat on B.
        # That inverted those votes and made the page's own recorded hashes
        # fail the analysis check, so a real listener's answers were rejected.
        # It also leaked the answer key into the page, because the slot letter
        # said which arm was the baseline.
        items.append(
            {
                "pair_id": p.pair_id,
                "utterance_id": p.utterance_id,
                "text": p.text,
                "a": {"side": "A", "src": f"clips/{p.pair_id}-A.wav", "hash": p.side_hash("A")},
                "b": {"side": "B", "src": f"clips/{p.pair_id}-B.wav", "hash": p.side_hash("B")},
            }
        )

    return f"""<!doctype html>
<html lang="{lang}">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{title}</title>
<style>
:root {{
  color-scheme: light dark;
  /* The page surface and its text, as two named values. The pressed button
     fills with the text color and flips to the surface color, which is the
     only inversion that stays readable in both light and dark mode. */
  --surface: Canvas;
  --ink: CanvasText;
}}
body {{ font: 16px/1.5 system-ui, sans-serif; margin: 0; padding: 1rem;
  background: var(--surface); color: var(--ink); }}
main {{ max-width: 40rem; margin: 0 auto; }}
h1 {{ font-size: 1.25rem; }}
p.hint {{ opacity: .8; }}
.pair {{ border: 1px solid currentColor; border-radius: .5rem; padding: .75rem; margin: 1rem 0; }}
.text {{ font-size: 1.1rem; margin: .25rem 0 .75rem; }}
audio {{ width: 100%; display: block; margin-bottom: .5rem; }}
.buttons {{ display: flex; gap: .5rem; flex-wrap: wrap; }}
button {{ flex: 1 1 8rem; padding: .75rem; font-size: 1rem; border-radius: .375rem;
  border: 1px solid currentColor; background: transparent; color: inherit; cursor: pointer; }}
button[aria-pressed="true"] {{ background: var(--ink); color: var(--surface); }}
button:disabled {{ opacity: .5; cursor: default; }}
/* An answered pair keeps its chosen button at full strength: that button is
   how the listener sees what they answered. */
button[aria-pressed="true"]:disabled {{ opacity: 1; }}
button.playboth {{ flex: 1 1 100%; margin-bottom: .5rem; }}
progress {{ width: 100%; }}
#done {{ display: none; }}
#done p {{ font-size: 1.1rem; }}
@media (prefers-reduced-motion: reduce) {{ * {{ transition: none !important; }} }}
</style>
</head>
<body>
<main>
<h1>{title}</h1>
<p class="hint">You will hear the same sentence read twice. Pick the one that sounds more
like a person talking. If you cannot tell, press <em>Both the same</em>. That is a useful
answer too.</p>
<p class="hint"><progress id="progress" value="0" max="{len(items)}"></progress>
<span id="counter">0 of {len(items)}</span></p>
<div id="pairs"></div>
<div id="done">
<h2>All done</h2>
<p id="score"></p>
<p><button id="download" type="button">Download your answers</button></p>
</div>
</main>
<script>
const PAIRS = {_json_for_html(items)};
const LANG = {_json_for_html(lang)};
const listenerId = (new URLSearchParams(location.search).get("listener") || "").trim();
const answers = [];

const pairsEl = document.getElementById("pairs");
const progressEl = document.getElementById("progress");
const counterEl = document.getElementById("counter");

function pick(pair, choice) {{
  if (pair.answered) return;
  pair.choice = choice;
  pair.answered = true;
  for (const side of ["A", "B"]) {{
    const btn = pair.el.querySelector(`[data-side="${{side}}"]`);
    btn.setAttribute("aria-pressed", String(choice === side));
  }}
  const tie = pair.el.querySelector('[data-choice="tie"]');
  tie.setAttribute("aria-pressed", String(choice === "tie"));
  pair.el.querySelectorAll("button").forEach(b => (b.disabled = true));
  answers.push({{
    pair_id: pair.pair_id,
    listener_id: listenerId,
    choice: choice,
    a_hash: pair.a.hash,
    b_hash: pair.b.hash,
    seconds: pair.startedAt === null ? null : (Date.now() - pair.startedAt) / 1000,
  }});
  progressEl.value = answers.length;
  counterEl.textContent = `${{answers.length}} of ${{PAIRS.length}}`;
  if (answers.length === PAIRS.length) finish();
}}

function build(pair) {{
  const el = document.createElement("div");
  el.className = "pair";
  el.innerHTML = `
    <div class="text"></div>
    <button type="button" class="playboth">Play both</button>
    <audio controls preload="none" src="${{pair.a.src}}"></audio>
    <audio controls preload="none" src="${{pair.b.src}}"></audio>
    <div class="buttons">
      <button type="button" data-side="A">First sounds better</button>
      <button type="button" data-side="B">Second sounds better</button>
      <button type="button" data-choice="tie">Both the same</button>
    </div>`;
  el.querySelector(".text").textContent = pair.text;
  pair.el = el;
  pair.startedAt = null;
  el.querySelector('[data-side="A"]').addEventListener("click", () => pick(pair, "A"));
  el.querySelector('[data-side="B"]').addEventListener("click", () => pick(pair, "B"));
  el.querySelector('[data-choice="tie"]').addEventListener("click", () => pick(pair, "tie"));
  // "Play both" plays the two clips in order, so a listener on a phone is
  // not asked to operate two players at once.
  const audioA = el.querySelector("audio");
  const audioB = el.querySelectorAll("audio")[1];
  el.querySelector(".playboth").addEventListener("click", () => {{
    if (pair.startedAt === null) pair.startedAt = Date.now();
    audioA.currentTime = 0;
    audioB.currentTime = 0;
    audioA.play();
  }});
  audioA.addEventListener("ended", () => audioB.play());
  pairsEl.appendChild(el);
}}

function finish() {{
  document.getElementById("done").style.display = "block";
  const ties = answers.filter(a => a.choice === "tie").length;
  document.getElementById("score").textContent =
    `You answered all ${{answers.length}} pairs. ${{ties}} were too close to call. Thank you.`;
  document.getElementById("download").addEventListener("click", () => {{
    const blob = new Blob([JSON.stringify({{
      listener_id: listenerId,
      lang: LANG,
      responses: answers,
    }}, null, 2)], {{ type: "application/json" }});
    const a = document.createElement("a");
    a.href = URL.createObjectURL(blob);
    a.download = `listener-${{LANG}}-${{listenerId || "anonymous"}}.json`;
    a.click();
  }});
}}

PAIRS.forEach(build);
</script>
</body>
</html>
"""
