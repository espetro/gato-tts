# tiny-tts 6d gate artifacts: durable locations and gate hardening

## Where the 6d gate artifacts live (as of 2026-12-28)

The listener-preference gate against the current release (backlog item 6d) has its
instruments, candidate packs and release packs in durable locations, NOT `/tmp`:

- `listener-6d/{ca,gl,pl}/` — the three instruments (page.html, clips/, pairs.json,
  manifest.json). 20 pairs each, plain suite, seed 7. Baseline side randomized 8 A / 12 B.
- `6d_candidates/{ca,gl,pl}_allint4/` — the all-int4 candidate packs, 3,967,013 bytes each,
  built from the same blended checkpoints as the release, 608/608 tensors identical.
- `6d_release/{ca,gl,pl}/` — the current release packs, 5,056,611 bytes each (52 INT4 + 102 INT8).
- Volume backup: `/Volumes/KeVagiBe/agents/cache/tiny-tts/6d/`.

The `pairs.json` / `manifest.json` provenance keys point at ABSOLUTE repo paths, not `/tmp`.
All 120 clips reproduce byte-identically on rebuild against different pack paths, which
confirms synthesis does not depend on pack location. The `.wav` clips are gitignored, so
`listener-6d/` adds no repo bloat but is still a durable on-disk copy.

## Two gate defects fixed in listener_analysis.py

1. A language counted as "won" on a single decided pair, so one listener tying on 19 pairs
   and picking the candidate on one could count as a language won, and two such languages
   would report ship=True on two answers. Fix: MIN_DECIDED_PAIRS = 10 floor; a language
   below the floor is reported as "too little data" and counts toward the gate in neither
   direction.
2. The same answer file scored twice (or a listener answering the same pair again) was
   counted twice, inflating the count and narrowing the interval beyond what the panel
   justifies. Fix: a (listener, pair) answer is scored once and repeats are reported as
   duplicates (n_duplicate counter).

Tests added for both in eval/tests/test_listener.py. Eval suite: 759 passed, 1 skipped.
Run with `PYTHONPATH=.:eval` (the eval tests import both `ttseval` and `training`).

## What is left for 6d

Only a native listener per language. Nothing on the agent side is pending: the instrument,
the candidate, the gate and the reproducibility are all verified. Each session is 20 pairs,
under five minutes, one language per listener, delivering `listener-<lang>-<listener>.json`
back for `python -m ttseval.listener_analysis --instrument ... --gate`.
