# ScholarRAG — Claude Code notes

Python 3.11+ RAG research assistant (`src/scholarrag`: FastAPI + Typer) with a Next.js 16 UI in `web/`.
Checks (same as CI): `ruff check src tests`, `mypy`, `pytest`; in `web/`: `npm test`, `npm run typecheck`, `npm run build`.

## Delegating to subagents

Project subagents live in `.claude/agents/` and are documented in `docs/SUBAGENTS.md`.
Hand routine, well-scoped work to them, and keep design, behaviour changes in `src/`, and debugging here.

- Finding code / "where is X" → `code-scout` (haiku, read-only)
- Running tests → `test-runner` (haiku, read-only)
- ruff / mypy cleanup → `lint-fixer` (haiku)
- Docstrings, README, CLI help, config comments → `docs-writer` (haiku)
- New pytest tests for existing code → `test-writer` (sonnet)
- Small `web/` UI edits → `web-ui-tweaker` (sonnet)

Give each agent a concrete target (file, function, or test id) and the outcome you expect. Check its report before you act on it.
