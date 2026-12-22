# Session keep-alive for Kaggle and Colab via Lilo/desktop_browser

Date: 2026-12-22. Companion to `2026-12-21-kaggle.md` and `2026-12-21-colab.md`.
Question: the reference pilot should run on Kaggle or Colab (user decision, superseding
the HF Jobs reference venue); what does it take to keep a free-tier session alive for
the length of a run, and what can Lilo's `desktop_browser` MCP automate of that?

Empirical basis so far: both platforms are signed in in the user's Lilo Default profile
(Kaggle as `espetro`/joqsocjoq, Colab as quino.terrasa@gmail.com). Verified live on
2026-12-22: notebook creation, runtime allocation, cell execution and output streaming
all work through desktop_browser with no human intervention beyond pre-existing sign-in.

## 1. What actually ends a session

Colab, official:
- "Idle timeouts only apply if code execution terminates."
  (https://research.google.com/colaboratory/faq.html) — the single most important fact.
  A running training loop is itself the keep-alive; the idle clock only starts when the
  kernel goes quiet.
- Free tier: 12 h max lifetime; priority is given to "users who are actively programming
  in a notebook"; runtimes may be terminated for "bypassing the notebook UI".
- Colab has an "Are you still there?" dialog with a reCAPTCHA challenge. The 2026-12-07
  release notes say "The reCAPTCHA challenge is no longer hidden behind the 'Are you
  still there?' dialog (#6192)" — it is a deliberately visible human-presence check,
  and it is the one obstacle no automation should try to defeat.

Kaggle, official:
- Interactive sessions die after an idle timeout (docs say 20 min, one guide says 60 —
  unresolved discrepancy). Quota burns while any GPU session is open.
- "Save & Run All" (batch) execution is server-side: the browser can close, the laptop
  can sleep, the run continues up to the 12 h cap, and the outputs persist as a
  versioned, downloadable bundle. Sources: https://www.kaggle.com/docs/notebooks.

## 2. Consequence: the two platforms need opposite strategies

**Kaggle needs no keep-alive at all.** The correct architecture is batch-first:
trigger "Save & Run All" (or `kernels push` / MCP `save_notebook`), close the browser,
poll status, download outputs. Any effort spent on keeping an interactive Kaggle
session alive is effort spent on the wrong session type. desktop_browser's role is
limited to the trigger click and visual debugging — both minutes of work.

**Colab's keep-alive is kernel activity, not fake interaction.** Since the idle timer
only runs when execution has terminated, a well-formed training notebook never goes
idle while work remains. What actually needs automation is failure recovery, not
presence simulation:

1. Runtime reclamation while executing — should not happen per the FAQ, but community
   reports disagree; this is what the experiment below measures.
2. Frontend disconnects (network drops, browser/tab crash, Lilo putting the tab to
   sleep): the backend keeps executing, but output streaming stops and the frontend
   may need a click on "Reconnect".
3. The "Are you still there?" reCAPTCHA dialog: if it appears and is not answered,
   the runtime is at risk. This dialog is a human-presence oracle by design. An agent
   can detect it and click the affirmative button — that click is the user attesting
   presence, which is exactly what the user's own operator-agent is for — but the
   reCAPTCHA challenge itself is a hard wall: if Google requires the challenge rather
   than the plain dialog, the session is effectively human-gated, and the correct
   response is to treat Colab free tier as supervised-only compute and prefer Kaggle.
4. End-of-run idle: once the last cell finishes, the idle clock starts. The notebook
   should either checkpoint everything durable before that point or keep a final cell
   tailing the training log so the kernel stays busy until artifacts are off the box
   (Drive copy, since runtime disk is ephemeral).

## 3. The desktop_browser supervisor loop

Shape (Orca/coordinate Monitor pattern — never busy-poll in the foreground):

- The notebook runs in a dedicated Lilo tab in the user's Default profile.
- A coordinate timer job wakes the supervising agent every ~15-25 min (jittered, not
  robotic). Each wake is a few MCP calls: read the toolbar/connect status region,
  screenshot on doubt.
- The supervisor's action vocabulary, in escalating order:
  1. Nothing — kernel busy, ticks advancing. Expected 90%+ of wakes.
  2. Click "Reconnect" if the frontend dropped.
  3. Answer the plain "Are you still there?" dialog if present.
  4. Stop and alert the user if a reCAPTCHA challenge blocks the dialog, if the
     runtime was reclaimed, or if ticks stopped advancing with the kernel supposedly
     busy (evidence of execution kill — the signal that free Colab cannot run this
     workload even supervised).
- Lilo itself sleeps tabs left alone (browser_config `idlePosture`), but the user set
  their tabs to never sleep on 2026-12-22, so the deployment configuration keeps the
  notebook tab at full rate and the slept-tab failure mode is designed out rather than
  tolerated. The running experiment therefore measures the production configuration,
  not the degraded one.

ToS read: this loop operates the notebook UI exactly as a human operator would —
open tab, reconnect when dropped, answer presence dialogs. It does not bypass the
notebook UI (the terminable pattern), does not inject synthetic input into the page,
and does not touch the reCAPTCHA. It is the sanctioned interactive usage pattern with
an agent as the operator. What it must never become is a presence-simulation bot that
manufactures interaction solely to defeat idle detection; nothing in the design
requires that, because execution itself is the activity.

## 4. Live experiment (running as written)

Scratch notebook `Untitled0.ipynb` (Drive id 112YRDkrZzxrShUBi97Z34WQC0T5tmAzD, owned
by the quino.terrasa account), one CPU cell printing `tick NNN <utc-iso>` every 30 s
for 120 ticks (60 min), started 2026-12-22T07:49:55Z in Lilo tab 23.

- Phase A (~07:50-08:15Z): tab open in Lilo, untouched. Measures: does an unattended
  open Lilo tab keep streaming, does Lilo sleep it, does any dialog appear.
- Phase B (~08:15-08:35Z): tab closed entirely, reopened after. Measures: does
  execution survive frontend closure (FAQ says the idle clock only starts when
  execution terminates — so it should), and do outputs written while closed appear
  on reopen.
- Readout: gaps or truncation in the tick sequence vs wall clock.

## Results (measured 2026-12-22, same day)

Verified from the output DOM after completion, not from screenshots:

- **120/120 ticks, sequence errors: none, min gap 30.001 s, max gap 30.014 s** across
  the full hour (first 07:49:55.008Z, last 08:49:25.186Z). No gap, duplication or
  truncation anywhere, including the ~35 cumulative minutes with no browser open
  anywhere (tab closed 08:14:49Z-08:23Z and 08:23:40Z to end).
- **Tab open, untouched, 25 min (phase A):** live streaming, no disconnect, no
  presence dialog, no reCAPTCHA, drift-free.
- **Tab closed (phase B):** execution continued at exact cadence. On reopen, the
  frontend reattached by itself ("Connecting" / "Resuming execution") with the full
  output already in the document. No reconnect click needed.
- **End of run:** execution terminated 08:49:55Z; the runtime was still allocated and
  the frontend still connected several minutes later (RAM/Disk gauges live), consistent
  with the idle clock starting only at termination. Still no presence dialog.
- **Never once observed:** the "Are you still there?" dialog or any reCAPTCHA, during
  60 min of execution plus post-termination idle. One hour is too short to conclude
  they do not exist for this account; the supervisor design keeps the dialog branch.
- Editor mechanics note for future notebook automation: `insert_text` into a Colab cell
  is subject to editor auto-indent doubling indented lines; write loop bodies as
  colon-line simple suites (`for ...: stmt; stmt`) or verify before running. cmd+a then
  insert replaces cell content correctly when the editor has focus.

Consequence for the pilot and later training runs:

1. **Colab supervised usage needs no browser babysitting during a run.** The FAQ line
   "idle timeouts only apply if code execution terminates" held exactly. The supervisor
   loop reduces to: trigger the run, close everything, reopen at checkpoints to verify
   progress and pull artifacts — operationally the same shape as Kaggle batch.
2. **The hard wall that remains is not idle detection but preemption and the 12 h cap:**
   neither is observable in a 1 h CPU test, and both are handled by the self-driving
   notebook design (atomic checkpoints, artifacts off the runtime before the last cell
   ends), not by any browser automation.
3. **The reCAPTCHA presence check is the one unmeasured risk.** If it ever fires
   mid-run and goes unanswered, the session is human-gated; the correct response is
   detecting it fast (supervisor screenshot diff) and alerting the user, never
   automation. Kaggle batch remains the venue with no such surface at all.

## 5. What this means for the pilot

- The pilot itself (~100 steps, minutes of GPU time plus data prep and eval) fits
  inside even a single interactive Colab hour. Keep-alive only matters for the real
  training runs that follow, but the pilot is the cheap venue to validate the
  supervisor loop end to end.
- Recommended split: Kaggle batch as the reference venue (no keep-alive surface at
  all, 30 GPU h/week, sanctioned headless), Colab supervised-interactive as the
  second venue and debugger. This inverts the 2026-12-21 decision only in that
  HF Jobs drops to optional paid overflow, per user direction.
- The notebook must be written self-driving either way: atomic checkpoints every
  ~25 steps, fp16+GradScaler hard-coded on T4 (sm_75), GPU assertion at step 0,
  artifacts copied to Drive/private Kaggle dataset before the kernel goes idle.

## Open empirical questions (the experiment answers 1-2)

1. Does execution continue with the browser tab fully closed? (FAQ implies yes.)
2. ~~Does a Lilo-slept tab drop the frontend websocket?~~ Moot as of 2026-12-22: the user's Lilo tabs are set to never sleep.
3. Does the "Are you still there?" dialog appear during active execution, or only after?
4. Does the reCAPTCHA challenge trigger for this account at all, and at what cadence?
