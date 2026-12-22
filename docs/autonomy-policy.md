# Autonomy policy: tiny-tts implementation

2026-12-22. The user directed the plan implementation to run fully autonomously with
minimal or no user intervention. This document is the contract every agent working on
the repo follows. It sits next to AGENTS.md; AGENTS.md hard rules still apply and this
document cannot relax them.

## May run without asking

- All local code work: writing, testing, committing on the local repo, harness runs,
  smoke tests within the Apple Silicon policy (tiny, seconds).
- Free-tier compute within budget caps, self-driving notebook or batch shapes only:
  - Kaggle: at most 3 GPU h per day and 12 GPU h per week of the 30 h quota; one
    active session at a time; batch "Save & Run All" or API-push shape, never babysat
    interactive sessions.
  - Colab: CPU/GPU sessions up to 2 h each, supervised trigger-then-checkpoint shape
    per `docs/research/2026-12-22-session-keepalive.md`. Browser operations in the
    user's Lilo Default profile are allowed: opening notebooks, running cells,
    reconnecting, reading outputs. Never answer a reCAPTCHA, never simulate presence.
  - Local model downloads up to 1 GB; anything larger goes on remote jobs or is
    escalated if no remote path exists.
- Eval-harness iterations: agents may propose and run data-mix, hyperparameter and
  code mutations **within a gate**, at most 5 iterations per gate failure; every
  iteration is scored by `eval/ttseval` and logged in the eval database. The harness
  decides; no agent grades its own output (AGENTS.md rule 1).
- Conservative license resolution: when a provenance question is unclear, downgrade
  the artifact to `research-only` and route around it instead of asking.
- Reading `KAGGLE_USERNAME`/`KAGGLE_KEY` (and future credentials) from the repo-root
  `.env`. Never print them, never write them into reports, notebooks, kernels,
  commits, logs or artifact metadata. Notebook code must read them from environment
  or Kaggle secrets, never embed them.

## Must escalate to the user (stop and report, do not guess)

- Any paid compute or anything that attaches a payment method (AGENTS.md rule 3).
- A reCAPTCHA or human-presence challenge anywhere. Detection: report and wait.
- Shipping, launch, voice casting, listening-test design and any human-facing text
  (goes through humanizer regardless).
- A gate regression tradeoff that is a judgment call rather than a number
  (e.g. worse WER for better naturalness).
- Destructive operations: deleting datasets, versions, runtimes with content,
  branches, or eval history.
- The same gate failing after the 5-iteration cap, or two consecutive infrastructure
  failures of the same kind (e.g. Kaggle push rejected twice).
- License questions that cannot be resolved conservatively (no research-only route).
- Kaggle/Colab account warnings, captchas, suspensions or ToS notices of any kind.

## Caps and circuit breakers

- Weekly compute ceiling across all venues: 12 Kaggle GPU h + 6 Colab GPU h until
  the pilot measurements revise them.
- Any single runaway: a run exceeding its planned wall time by 2x is killed and
  reported, not extended.
- Agents never edit this policy, the eval harness gates, or the hard-text suites to
  make a failing run pass. Changes to those files require user-visible commits with
  migration notes per AGENTS.md rules 4-5, and are escalated when they affect
  comparisons.

## Harness diversity (user directive 2026-12-22)

Workers are spread across harnesses, never stacked on one provider: rotate devin,
opencode2, claude, codex, antigravity and the other installed agent CLIs. Within a
harness pick the model by task shape: plan modes for design-heavy work, execute/default
modes for implementation, haiku/free-router lanes for mechanical chores, strong lanes
for anything touching gates or licensing. Beyond load spreading and cost, diversity is
a verification hedge: review or verification of one worker's output goes to a different
harness than the author whenever practical, so a single model family's blind spots
cannot both write and approve the same work — the cross-check version of AGENTS.md
rule 1.

## Coordination mechanics

- The coordinating chat dispatches Orca workers for unit work, waits on worker_done
  or coordinate timer mail, never busy-polls.
- Test/compile starvation is real on this machine: 4 concurrent workers each running full-suite pytest pushed load average past 20 and one worker's run accumulated 9s CPU in 20min wall, mimicking a hang (2026-12-22, kimi train-kernel task). Worker specs must direct heavy test/compile runs through `coordinate run` (or at minimum `flock /tmp/tsc.lock`) and workers must treat a near-zero-CPU-rate "hang" as starvation evidence first: check `ps` for competing test runs and retry once load clears before suspecting test code.
- Workers write reports to `/tmp` or `docs/`, send worker_done with evidence paths.
- Watchdog: a coordinate timer job re-armed at each wake; if it fires with no worker
  activity in progress, the coordinator audits state and either continues the DAG or
  reports a stall to the user.
