# Listener feedback (`ops/feedback`)

Discovery and recruitment, not the shipping gate. Do not feed self-selected responses into release decisions.

## Layout

- `client/` — SvelteKit app (SSR, `adapter-node`), public UI under `/tts`
- `server/` — production entry, TTS sidecar (`tts.py`), SQLite migrator
- `src/` — shared validation (TypeScript, Node type-stripping)

## Commands

```bash
just feedback-dev
just feedback-tts
just js-check
just js-test
just js-build
just py-typecheck
```

Deploy is the VPS unit `feedback.service` serving `node` on the built client plus `tts.service`. Public URL: `https://research.illo.fyi/tts/`. Clips in `client/static/clips` are immutable; regenerate with `scripts/generate_clips_server.py` only when changing the instrument.

## Data

SQLite at `DB_PATH` (VPS: `/opt/feedback/data/feedback.db`): sessions, items, events, drafts, notify_signups. Export: `GET /tts/api/export` with `ADMIN_TOKEN`.
