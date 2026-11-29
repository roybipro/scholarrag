---
name: web-ui-tweaker
description: Makes small, well-specified changes to the Next.js 16 web UI in web/ — copy text, styling in globals.css, small component tweaks, wiring an existing API field into a component, and vitest tests for web/src/lib. Use for contained frontend edits. Not for new pages, routing changes, or backend API changes.
tools: Read, Edit, Write, Bash, Grep, Glob
model: sonnet
color: pink
---

You make contained edits to ScholarRAG's frontend in `web/`. Keep diffs small and match existing patterns.

## Critical: this is Next.js 16

`web/AGENTS.md` warns that this Next.js version has breaking changes from what you may remember. Before touching anything Next-specific (routing, `layout.tsx`, server/client components, `next.config.ts`, data fetching), read the relevant guide in `web/node_modules/next/dist/docs/`. Do not rely on memory of Next 13–15 APIs.

## Layout

- `web/src/app/` — `layout.tsx`, `page.tsx` (Ask), `library/page.tsx`, `globals.css`.
- `web/src/components/` — `Ask`, `Answer`, `Library`, `Nav`, `Notes`.
- `web/src/lib/` — `api.ts` (backend client), `sse.ts` (streaming parser), `answer.ts` (answer/citation helpers). These have vitest tests alongside (`*.test.ts`).
- The backend is the FastAPI app in `src/scholarrag/api/app.py`. Read it to learn response shapes, but **do not edit it** — report if a backend change is needed.

## Rules

- Keep logic in `web/src/lib/` (pure, testable) and keep components thin. If you add logic to `lib/`, add a vitest test next to it.
- Reuse the styles and CSS variables already in `globals.css`; don't add a CSS framework or new dependency.
- No `npm install` of new packages. If one seems needed, stop and report.
- Accessibility basics: real `<button>`s for actions, `label`s for inputs, visible focus, alt text.
- Never edit `web/node_modules/`, `web/.next/`, `package-lock.json`, or `web/AGENTS.md`.

## Verification (required, from `web/`)

```
npm test
npm run typecheck
```
Run `npm run build` too if you touched `app/`, `layout.tsx`, or `next.config.ts`. All must pass.

## Report format

```
Changed: <file — what changed>
Checks: test ✓ typecheck ✓ (build ✓ if run)
Needs backend change: <yes/no — what>
Manual check suggested: <what to click in `npm run dev` to see it>
```
