# Claude Code subagents

ScholarRAG ships six project subagents in `.claude/agents/`. They let the main Claude Code session hand routine, well-scoped work to cheaper, faster models, and keep the most capable model for design, debugging and cross-module changes.

Claude Code loads them when a session starts. You can see and edit them with `/agents`. Each one shows in the terminal in its own color, so you can tell which agent is working.

## Roster

| Agent | Color | Model | Can edit? | Use it for |
|---|---|---|---|---|
| `code-scout` | 🟣 purple | haiku | no | Find where something is defined, used or configured, with `file:line` answers |
| `test-runner` | 🟢 green | haiku | no | Run pytest / vitest and get a short pass/fail report |
| `lint-fixer` | 🟡 yellow | haiku | yes (`src/`, `tests/`) | Make `ruff` and strict `mypy` pass with minimal mechanical fixes |
| `docs-writer` | 🔵 cyan | haiku | yes (docs, docstrings, help text) | Bring README, docstrings, config comments and CLI help in line with the code |
| `test-writer` | 🔷 blue | sonnet | yes (`tests/` only) | Add offline pytest tests using `FakeLLM`, `HashEmbedder` and `make_pdf` |
| `web-ui-tweaker` | 🩷 pink | sonnet | yes (`web/src/` only) | Small Next.js 16 UI edits plus vitest tests for `web/src/lib` |

### Why these models

- **haiku**: the task is mechanical, or it's read-only and checked by a tool (ruff, mypy, pytest). Mistakes are cheap and easy to spot.
- **sonnet**: the task needs judgement inside a narrow boundary, such as designing a good test case or respecting Next.js 16 API changes. The output is still verified by tests and typecheck.
- **Main session (Opus)**: keeps anything that changes behaviour in `src/`, retrieval/generation/eval logic, API contracts, architecture, or debugging a failure the agents reported.

## What stays with the main session

Don't delegate these:

- Changing retrieval, chunking, prompting, faithfulness or metric logic.
- New CLI commands, API endpoints or config keys.
- Fixing a bug that `test-writer` found (it marks the test `xfail` and reports it).
- Anything touching `docs/PRD.md`, `pyproject.toml`, CI, or dependencies.
- Security-sensitive code: API keys, provider config, file upload handling.

## Typical workflows

**Feature done → ready to commit**

1. Main session implements the change.
2. `lint-fixer` cleans up ruff/mypy.
3. `test-runner` confirms everything is green.
4. `docs-writer` updates README / help text if user-facing behaviour changed.

**Raise coverage on a module**

1. `test-runner` with `--cov --cov-report=term-missing` finds the uncovered lines.
2. `test-writer` gets those lines and the module path.
3. If it reports `xfail` bugs, the main session fixes them.

**Unfamiliar area**

1. `code-scout`: "where is reciprocal rank fusion implemented and configured?"
2. Main session reads only the files it points to.

## Guardrails built into every agent

- A **tool allowlist**: the read-only agents have no Edit/Write tools at all.
- **Explicit "not allowed" lists**, for example no `# type: ignore`, no new npm packages, no edits to `src/` from `test-writer`.
- **Required verification commands** before reporting (pytest, ruff, mypy, `npm test`, `npm run typecheck`).
- A **fixed report format**, so results are short and easy for the main session to act on.
- **Offline tests only**: no real LLM calls or model downloads, matching `tests/conftest.py`.

## Invoking them

Claude delegates on its own based on each agent's `description`. You can also ask for one directly:

```
Use the test-runner agent to run tests/test_retrieval.py
Have test-writer add tests for src/scholarrag/evaluation/calibration.py
Ask code-scout where the SSE events are emitted
```

## Adding or changing an agent

Each file is Markdown with YAML frontmatter:

```yaml
---
name: kebab-case-name          # must be unique
description: When to use it    # Claude routes on this, so be specific
tools: Read, Grep, Glob        # allowlist; omit to inherit all tools
model: haiku | sonnet | opus | inherit
color: red | blue | green | yellow | purple | orange | pink | cyan
---
<system prompt: scope, project rules, not-allowed list, verification, report format>
```

The colors still free are **red** and **orange**. Keep one color per agent so they stay easy to tell apart. Restart the session, or use `/agents`, to pick up changes.
