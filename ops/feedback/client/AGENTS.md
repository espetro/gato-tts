# Feedback client

Svelte 5 + SvelteKit + Vite. Public path base is `/tts`.

## Design system

Interactive UI is **bits-ui** primitives composed in `$lib/ui`. Pages and feature components (`$lib/components`, `routes`) must import those wrappers, not raw `bits-ui` and not unstyled native controls for the same jobs.

| Job | Import |
| --- | --- |
| Button / link-button | `$lib/ui/button.svelte` |
| Select | `$lib/ui/select.svelte` |
| Text / email field | `$lib/ui/text-field.svelte` |
| Radio chips | `$lib/ui/radio-group.svelte` |
| Checkbox chips | `$lib/ui/checkbox-group.svelte` |
| Single checkbox | `$lib/ui/checkbox.svelte` |
| Slider / range | `$lib/ui/slider.svelte` |
| Progress | `$lib/ui/progress.svelte` |
| Callout / alert | `$lib/ui/callout.svelte` |
| Textarea | `$lib/ui/textarea.svelte` |
| Skeleton / loading placeholder | `$lib/ui/skeleton.svelte` |
| Label | `$lib/ui/label.svelte` |

Styling is Tailwind v4 utilities on those wrappers (`@theme` tokens in `src/app.css`). Do not add a second component library (daisyUI, shadcn copies, ad-hoc CSS chip kits). Layout chrome (card, shell) may use existing `@layer components` classes. Flow progress is the Progress bar, not a dot stepper. Transcript callouts take `success` / `warning` / `danger` from the understood answer. Language confirmation is a stacked Callout plus Select, never an inline wrapped row.

## Commands

```bash
just feedback-dev
just js-check
just js-build
```

## Rules

- Config is TypeScript (`svelte.config.ts`, `vite.config.ts`). No new `.js` / `.mjs` source.
- TypeScript 7.1 via the workspace catalog.
- Quality is not proven by this app; `eval/ttseval` remains the only grader.
