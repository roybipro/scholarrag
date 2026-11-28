# ScholarRAG

Grounded question answering over your own research papers. Every claim in an answer carries a
`[n]` citation to a real passage, and every claim is checked for faithfulness against its source.
Retrieval and faithfulness are measurable with a built-in evaluation harness.

Full requirements: [`docs/PRD.md`](docs/PRD.md).

## Status

| Milestone | Scope | State |
|---|---|---|
| M0 Setup | repo, config, CLI, CI | done |
| M1 Ingest + dense retrieval | FR-1..3, 8, 10..13, 17, 36, 37 | done |
| M2 Answers with citations | FR-18..21, `ask` | done (Ollama + Anthropic clients) |
| M3 Evaluation harness | FR-28..31 | done |
| M4 Faithfulness | FR-24..26 | LLM judge + validation tooling done; **your 100 hand labels still to do** |
| M5 Quality upgrades | FR-14 hybrid, FR-15 rerank, FR-16 filters, FR-23 threshold | implemented, off by default; section detection (FR-4, FR-9) not started |
| M6 API + UI | FR-34 API done; streaming (FR-22) and web UI (FR-35) not started |

## Setup

Requires Python 3.11–3.13 (PyTorch / FAISS have no wheels for 3.14+ yet).

```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"

# Local LLM (default, zero cost, papers never leave the machine)
brew install ollama        # or see ollama.com
ollama serve &             # if not already running as an app
ollama pull llama3.1:8b
```

The first run downloads the embedding model `BAAI/bge-small-en-v1.5` (~130 MB).

## Usage

```bash
cp ~/papers/*.pdf data/raw/
scholarrag ingest data/raw/ --tag thesis        # idempotent; duplicates & bad files are skipped
scholarrag docs                                  # list doc IDs, years, tags
scholarrag edit d_3f2a9c1b7e44 --year 2023 -t rag -t hallucination

scholarrag ask "Does hybrid retrieval improve recall over dense retrieval?"
scholarrag ask "..." --mode hybrid --tag rag -k 8 --json
scholarrag ask "..." --no-check                  # skip the faithfulness pass (faster)

scholarrag serve                                 # REST API at http://127.0.0.1:8000/docs
```

### Evaluation

```bash
cp gold/questions.example.jsonl gold/questions.jsonl   # then write your own questions
scholarrag eval gold/questions.jsonl                    # retrieval: recall@1/3/5/10, MRR
scholarrag eval gold/questions.jsonl --generate         # + faithfulness, refusal accuracy
scholarrag eval gold/questions.jsonl --mode hybrid --name hybrid
```

Each run writes `runs/<timestamp>[-name]/config.yaml`, `metrics.json` and `results.jsonl`.
Gold items with `"expected_docs": []` are "not in corpus" questions; they count towards
`refusal_accuracy_not_in_corpus`, not towards recall.

### Validating the faithfulness checker (M4)

PRD section 11: label 100 claims by hand and report agreement with the automatic checker
before quoting any faithfulness number.

```bash
scholarrag eval gold/questions.jsonl --generate --name judged     # answers + judge labels
scholarrag claims export runs/*-judged --n 100                     # -> data/labels/claims.jsonl
scholarrag claims label                                            # blind, resumable, saves each answer
scholarrag claims rejudge --model qwen2.5:14b                      # optional: a second judge, same claims
scholarrag claims agreement -o docs/faithfulness-validation.md     # κ (3-way + binary), 95% CIs, confusion
```

- The labeller never shows the judge's label, so your labels stay independent.
- `--stratify` balances the sample across the judge's labels so rare `unsupported` cases are
  represented; say so when reporting, since it changes the class mix.
- Binary κ (supported vs not) is the one that matters for the faithfulness score; 3-way κ
  also tests the partial / unsupported distinction.
- Set `faithfulness.model` in the config to judge with a different model than the generator.
- The label file contains paper text, so it lives in git-ignored `data/labels/`. The
  agreement report has no paper text and is safe to commit.

## Configuration

All settings live in [`configs/default.yaml`](configs/default.yaml). Precedence:
CLI flags > `SCHOLARRAG_*` env vars > YAML. Nested keys use `__`:

```bash
SCHOLARRAG_RETRIEVAL__TOP_K=8 SCHOLARRAG_EMBEDDING__MODEL=BAAI/bge-base-en-v1.5 scholarrag index
scholarrag --config configs/my-experiment.yaml eval gold/questions.jsonl
```

Changing the embedding model requires `scholarrag index` (the stored index records which
model built it and refuses to mix them). The document registry is kept.

**Hosted LLM (opt-in).** `export ANTHROPIC_API_KEY=...` and set `llm.provider: anthropic` and a
model such as `claude-sonnet-5-5`. The question and retrieved passages are then sent to the API;
a warning is logged when this is enabled.

## Layout

```
src/scholarrag/
  config.py               typed settings (YAML + env + overrides)
  ingest/                 pdf extraction, chunking, ingestion pipeline
  storage/registry.py     SQLite documents + chunks
  retrieval/              embedder, FAISS index, retriever (dense / hybrid RRF / rerank / filters)
  generation/             prompt, LLM clients, citation parser, faithfulness judge, answerer
  evaluation/             metrics, gold set, run folders
  api/app.py              FastAPI
  cli.py                  Typer CLI
  service.py              wires components together for CLI + API
```

## Development

```bash
pytest --cov      # offline: tests use a hashing embedder and a scripted fake LLM
ruff check src tests
mypy
```

Papers (`data/`), indexes and `runs/` are git-ignored. Never commit `.env`.
