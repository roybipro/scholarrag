# ScholarRAG — Product Requirements Document

| Field | Value |
|---|---|
| Product | ScholarRAG |
| Owner | Bipro Roy |
| Status | Draft v0.1 |
| Last updated | 2026-11-28 |
| Target | Personal research assistant for literature review, paper Q&A, and thesis work |

---

## 1. Summary

ScholarRAG is a retrieval-augmented generation (RAG) system for academic research. A researcher uploads papers (PDF, later LaTeX/Markdown/BibTeX), asks questions in natural language, and receives answers that are grounded in the uploaded papers, with a citation for every claim. Every answer is checked for faithfulness, so the system reports when a claim is not supported by its cited source.

The product has two goals that are equally important:

1. **Useful research assistant.** Find, compare, and summarize papers faster than manual reading.
2. **Trustworthy answers.** Make hallucination visible and measurable. This is also a research contribution, so the evaluation harness is a first-class feature, not an afterthought.

## 2. Problem Statement

Researchers reading many papers face three problems:

- **Finding** the relevant passage across dozens of PDFs is slow. Keyword search misses paraphrases, and general chatbots do not know the user's corpus.
- **Synthesizing** across papers (comparing methods, tracking a metric over time, summarizing a sub-field) is tedious and error-prone.
- **Trusting** LLM output is hard. Generated citations can be fabricated, and a real citation can point to a paper that does not say the claim. Researchers need to check every claim, which defeats the purpose.

Existing tools (general chat assistants, commercial "chat with PDF" apps) either do not expose their retrieval and grounding logic, or do not measure faithfulness. ScholarRAG is built to be inspectable, configurable, and measurable.

## 3. Goals and Non-Goals

### Goals (v1)

- G1. Ingest a corpus of research papers (PDF) with reliable text, section, and page metadata.
- G2. Answer natural-language questions over the corpus with inline citations `[Paper, p.X]`.
- G3. Return the exact source passages used for each answer so the user can verify them.
- G4. Provide retrieval and generation settings (chunk size, top-k, embedding model, LLM) without code changes.
- G5. Provide an evaluation harness: a gold question set, retrieval recall@k, and an automatic faithfulness score for each answer.
- G6. Run locally on a single machine with a clear path to a hosted deployment later.

### Non-Goals (v1)

- Multi-user accounts, authentication, and billing.
- Searching the open web or external databases (arXiv, Semantic Scholar). This is planned for v2.
- Full-text editing or writing a thesis for the user. The system supports reading and verification; it does not write the thesis.
- Parsing mathematical formulas and figures into structured form. Figures and tables are captured as text only in v1.
- Mobile app.

## 4. Users and Personas

**Primary user: Bipro (graduate-level researcher, final-semester BSc CSE, AIUB).** Interests: NLP, LLMs, RAG, LLM reliability and hallucination detection, graph neural networks, AI for healthcare. Works in Python and FastAPI. Wants a system that is also a learning tool and a publishable research artifact.

**Secondary user: any student or researcher** who needs to read a fixed set of papers and verify answers. Typical settings: literature review, thesis chapter preparation, PhD reading groups.

## 5. User Stories

| ID | As a… | I want to… | So that… |
|---|---|---|---|
| US-1 | researcher | upload a folder of PDFs | I can build a searchable corpus in one step |
| US-2 | researcher | ask a question about my papers | I get a direct answer without reading everything |
| US-3 | researcher | see the citation and the exact passage for each claim | I can verify the answer quickly |
| US-4 | researcher | see a warning when a claim is not supported by its source | I do not repeat an unsupported claim |
| US-5 | researcher | filter by paper, year, or tag before searching | the answer comes from the subset I care about |
| US-6 | researcher | compare two or more papers on one dimension (e.g., datasets, metrics) | I can build a comparison table |
| US-7 | researcher | summarize a paper or a set of papers | I can decide what to read in depth |
| US-8 | researcher | keep a gold set of questions with expected answers | I can measure whether the system is improving |
| US-9 | developer (Bipro) | switch embedding model, chunker, or LLM via config | I can run controlled experiments for my thesis |
| US-10 | developer | run a single command to rerun the evaluation | I can reproduce results |

## 6. Functional Requirements

Priority: **P0** = required for v1 MVP, **P1** = v1 complete, **P2** = later.

### 6.1 Ingestion

- FR-1 (P0): Accept PDF files via CLI (`scholarrag ingest <folder>`) and API (`POST /documents`).
- FR-2 (P0): Extract text per page. Record `doc_id`, `title` (from metadata or first page; user-editable), `page_number`, and file hash.
- FR-3 (P0): Skip duplicates using a SHA-256 file hash.
- FR-4 (P1): Detect section headings (e.g., Abstract, Introduction, Method, Results) and store `section` per chunk.
- FR-5 (P1): Handle scanned PDFs via OCR (optional dependency). If OCR is off, flag the document as "no text layer".
- FR-6 (P1): Parse BibTeX entries if provided and link them to documents by title or DOI.
- FR-7 (P2): Support `.tex`, `.md`, and `.txt` inputs.

### 6.2 Chunking and Indexing

- FR-8 (P0): Split text into chunks of configurable size (default 800 characters, 150 overlap). Every chunk keeps its `doc_id`, `page_number`, and `chunk_id`.
- FR-9 (P1): Section-aware chunking: do not split across section boundaries where possible.
- FR-10 (P0): Compute embeddings with a configurable model (default `BAAI/bge-small-en-v1.5`).
- FR-11 (P0): Store vectors in a local index (FAISS for v1). Persist index and metadata to disk so ingestion runs once.
- FR-12 (P1): Support re-indexing when the chunker or embedding model changes, without deleting the document registry.

### 6.3 Retrieval

- FR-13 (P0): Dense retrieval (cosine similarity) returning top-k chunks (default k = 5).
- FR-14 (P1): Hybrid retrieval: BM25 + dense, merged with Reciprocal Rank Fusion (RRF).
- FR-15 (P1): Cross-encoder reranking of the top-N candidates (default model `BAAI/bge-reranker-base`).
- FR-16 (P1): Metadata filters: by document, year, tag.
- FR-17 (P0): Return retrieval scores and chunk text with every result.

### 6.4 Generation and Citations

- FR-18 (P0): Build a prompt from the question and retrieved chunks. The prompt instructs the LLM to answer only from the provided context, and to say "I cannot find this in the provided papers" when the context is insufficient.
- FR-19 (P0): Each claim in the answer must carry a citation marker `[n]` that maps to a source chunk (paper title, page).
- FR-20 (P0): Return a response object with: `answer`, `citations` (list of chunk IDs, paper, page, quoted span), and `retrieved_chunks`.
- FR-21 (P0): LLM provider is configurable. v1 supports one API provider and one local provider (via Ollama).
- FR-22 (P1): Streaming responses in the API.
- FR-23 (P1): Refuse to answer when the best retrieval score is below a threshold (configurable).

### 6.5 Faithfulness Checking

- FR-24 (P1): For each answer, split it into claims and check each claim against its cited chunk. Output a label per claim: `supported`, `partially_supported`, `unsupported`, or `no_citation`.
- FR-25 (P1): Produce an answer-level faithfulness score = supported claims / total claims.
- FR-26 (P1): Mark unsupported claims in the UI and in the API response.
- FR-27 (P2): Use an NLI model as a cheaper alternative to LLM-as-judge. Compare both on the gold set (research question).

### 6.6 Evaluation Harness

- FR-28 (P0): Gold set file format: JSONL with `question`, `expected_docs` (list of doc IDs), `reference_answer` (optional), `tags`.
- FR-29 (P0): Compute recall@k and MRR for retrieval.
- FR-30 (P1): Compute faithfulness score across the gold set.
- FR-31 (P1): Save every run to `runs/<timestamp>/` with config snapshot, metrics, and per-question results.
- FR-32 (P2): Compare two runs in a markdown report (`scholarrag compare run_a run_b`).

### 6.7 Interfaces

- FR-33 (P0): CLI: `ingest`, `index`, `ask`, `eval`, `serve`.
- FR-34 (P0): REST API (FastAPI) with endpoints in Section 9.
- FR-35 (P2): Web UI (Next.js) for chat, source viewer, and paper library.

### 6.8 Configuration

- FR-36 (P0): All settings in `configs/default.yaml`, overridable by environment variables prefixed `SCHOLARRAG_` and by CLI flags.
- FR-37 (P0): Each run stores the full resolved config.

## 7. Non-Functional Requirements

| ID | Category | Requirement |
|---|---|---|
| NFR-1 | Performance | Ingest 50 papers (about 1,000 pages) in under 10 minutes on a laptop CPU with the small embedding model. |
| NFR-2 | Performance | Retrieval latency under 300 ms for a corpus of 10,000 chunks (excluding LLM generation). |
| NFR-3 | Reliability | Ingestion is idempotent: rerunning on the same folder adds no duplicates and does not crash on bad PDFs. Bad files are logged and skipped. |
| NFR-4 | Reproducibility | Same config + same corpus + same seed produces the same retrieval results. |
| NFR-5 | Privacy | Papers stay local by default. Any external LLM call is explicit in config, and the user is told which data leaves the machine. |
| NFR-6 | Cost | Default setup runs with zero paid API calls, using a local LLM through Ollama. Paid API is opt-in. |
| NFR-7 | Maintainability | Python 3.11+, type hints, `ruff` and `mypy` clean, test coverage at least 70% for `retrieval/` and `evaluation/`. |
| NFR-8 | Observability | Structured logs (JSON) for ingestion and query. Each query logs latency per stage. |
| NFR-9 | Security | No secrets in the repository. API keys read from environment variables only. |

## 8. System Architecture

```
          ┌────────────┐      ┌──────────────┐
PDFs ───▶ │  Ingestion │ ───▶ │  Chunker +   │
          │ (pypdf/    │      │  Metadata    │
          │  Docling)  │      └──────┬───────┘
          └────────────┘             │
                                     ▼
                           ┌───────────────────┐
                           │ Embedder (bge)    │
                           └────────┬──────────┘
                                    ▼
          ┌────────────┐   ┌───────────────────┐   ┌──────────────┐
Query ──▶ │ Retriever  │◀──│ Index (FAISS)     │   │ Doc registry │
          │ dense/BM25 │   │ + metadata store  │   │ (SQLite)     │
          │ + reranker │   └───────────────────┘   └──────────────┘
          └─────┬──────┘
                ▼ top-k chunks
          ┌────────────┐      ┌──────────────────┐
          │ Generator  │ ───▶ │ Faithfulness     │ ───▶ Answer + citations
          │ (LLM)      │      │ checker          │      + claim labels
          └────────────┘      └──────────────────┘
```

### Components

| Module | Path | Responsibility |
|---|---|---|
| Ingestion | `src/scholarrag/ingest/` | PDF extraction, hashing, metadata, section detection |
| Chunking | `src/scholarrag/ingest/chunking.py` | Fixed and section-aware chunkers |
| Embedding | `src/scholarrag/retrieval/embedder.py` | Wraps sentence-transformers models |
| Index | `src/scholarrag/retrieval/index.py` | FAISS index + metadata persistence |
| Retriever | `src/scholarrag/retrieval/retriever.py` | Dense, hybrid (RRF), reranking, filters |
| Generator | `src/scholarrag/generation/` | Prompt building, LLM clients, citation parsing |
| Faithfulness | `src/scholarrag/generation/faithfulness.py` | Claim splitting and support labelling |
| Evaluation | `src/scholarrag/evaluation/` | Gold set loading, metrics, run reports |
| API | `src/scholarrag/api/` | FastAPI app and routes |
| CLI | `src/scholarrag/cli.py` | Typer-based command line |

### Data flow for one question

1. Query is embedded.
2. Retriever returns top-N candidates (dense + BM25 if hybrid is on).
3. Reranker orders candidates; top-k are kept.
4. If best score is below threshold, return "not found" (FR-23).
5. Generator builds the prompt and calls the LLM.
6. Citation parser maps `[n]` markers to chunk IDs.
7. Faithfulness checker labels each claim.
8. Response is returned and logged with per-stage latency.

## 9. Data Model and API

### Storage

- **SQLite** (`data/scholarrag.db`): `documents` (id, title, file_hash, path, year, tags, status), `chunks` (id, doc_id, page, section, text, char_start, char_end).
- **FAISS index** (`data/indexes/<index_name>.faiss`): vectors keyed by chunk ID.
- **Runs** (`runs/<timestamp>/`): `config.yaml`, `metrics.json`, `results.jsonl`.

### REST endpoints (v1)

| Method | Path | Purpose |
|---|---|---|
| POST | `/documents` | Upload a PDF |
| GET | `/documents` | List documents with status |
| DELETE | `/documents/{id}` | Remove a document and its chunks |
| POST | `/index/rebuild` | Rebuild the index with current config |
| POST | `/query` | Ask a question; body: `question`, `filters`, `top_k` |
| POST | `/compare` | Compare papers on a dimension (P1) |
| POST | `/eval/run` | Run the gold set; returns run ID |
| GET | `/eval/runs/{run_id}` | Metrics and per-question results |
| GET | `/health` | Liveness check |

### Example response from `POST /query`

```json
{
  "answer": "Dense retrieval reduces hallucination when grounding is enforced [1]. Hybrid search improved recall in the cited study [2].",
  "citations": [
    {"index": 1, "doc_id": "d_01", "title": "Example RAG Paper", "page": 4, "chunk_id": "c_0132", "quote": "..."},
    {"index": 2, "doc_id": "d_07", "title": "Hybrid Retrieval Study", "page": 9, "chunk_id": "c_0611", "quote": "..."}
  ],
  "claims": [
    {"text": "Dense retrieval reduces hallucination when grounding is enforced.", "label": "supported", "citation": 1},
    {"text": "Hybrid search improved recall in the cited study.", "label": "partially_supported", "citation": 2}
  ],
  "faithfulness": 0.5,
  "retrieved_chunks": [],
  "latency_ms": {"retrieve": 42, "rerank": 118, "generate": 2310, "check": 905}
}
```

## 10. Technology Stack

| Layer | Choice | Reason |
|---|---|---|
| Language | Python 3.11+ | Ecosystem for NLP and ML |
| PDF parsing | `pypdf` (v1); `docling` as an optional upgrade | Simple first, better layout parsing later |
| Embeddings | `sentence-transformers`, default `BAAI/bge-small-en-v1.5` | Small, good quality, runs on CPU |
| Vector index | `faiss-cpu` | Fast, local, no server |
| Keyword search | `rank-bm25` | Simple hybrid baseline |
| Reranker | `BAAI/bge-reranker-base` via sentence-transformers | Quality boost, optional |
| LLM | Ollama (local, default) or an API client behind one interface | Zero cost default |
| Metadata | SQLite via SQLAlchemy | No server needed |
| API | FastAPI + Pydantic v2 | Familiar stack |
| CLI | Typer | Clean subcommands |
| Config | YAML + pydantic-settings | Typed config with env overrides |
| Testing | pytest, pytest-cov | Standard |
| Lint/type | ruff, mypy | Standard |
| Frontend (P2) | Next.js + TypeScript | Familiar stack, later phase |

## 11. Evaluation Plan

ScholarRAG is evaluated on three levels.

| Level | Metric | Definition | Target (v1) |
|---|---|---|---|
| Retrieval | Recall@5 | Share of questions where at least one expected doc appears in top 5 | ≥ 0.80 on the gold set |
| Retrieval | MRR | Mean reciprocal rank of the first expected doc | ≥ 0.60 |
| Generation | Faithfulness | Supported claims / total claims | ≥ 0.85 |
| Generation | Citation accuracy | Citations whose chunk actually contains the claim (human-checked sample) | ≥ 0.90 |
| System | p95 latency | End-to-end, excluding network to LLM | ≤ 5 s with local 7B model |

**Gold set:** start with 50 questions across 20 papers, written by the user, covering factual lookup, comparison, and "not in corpus" cases. The "not in corpus" cases test FR-23 and must return a refusal.

**Faithfulness checker validation:** label 100 claims by hand and report agreement (Cohen's kappa) between the automatic checker and the human labels. This validation is required before any faithfulness number is reported in a thesis or paper.

## 12. Milestones

| Phase | Scope | Exit criteria |
|---|---|---|
| M0 — Setup | Repo, config, CLI skeleton, CI (lint and test) | `scholarrag --help` works; CI green |
| M1 — Ingest and dense retrieval | FR-1 to FR-3, FR-8, FR-10 to FR-13, FR-17, FR-36, FR-37 | Ingest 20 papers; retrieval returns sensible top-5 on 10 manual queries |
| M2 — Answers with citations | FR-18 to FR-20, FR-21 (Ollama), FR-33 (`ask`) | Every answer has `[n]` markers that map to real chunks |
| M3 — Evaluation harness | FR-28 to FR-30, FR-31 | `scholarrag eval` produces recall@k, MRR, and a run folder |
| M4 — Faithfulness | FR-24 to FR-26 | Checker labels claims; validation on 100 hand-labelled claims |
| M5 — Quality upgrades | FR-14, FR-15, FR-4, FR-9, FR-23 | Measured improvement over M3 on the gold set |
| M6 — API and UI | FR-34, FR-22, FR-35 | Web chat with source viewer |
| M7 — Research write-up | Ablation study, error analysis | Draft results section |

## 13. Acceptance Criteria for v1 (M0 to M4)

- AC-1: `scholarrag ingest data/raw/` adds all valid PDFs, skips duplicates, and logs failures without stopping.
- AC-2: `scholarrag ask "…"` returns an answer where every claim has a `[n]` marker, and the citation list resolves to real chunks.
- AC-3: A question not covered by the corpus returns the refusal message, not an invented answer.
- AC-4: `scholarrag eval gold/questions.jsonl` produces `runs/<timestamp>/metrics.json` with recall@5, MRR, and faithfulness.
- AC-5: `pytest` passes; `ruff check` and `mypy` pass with no errors.
- AC-6: Switching the embedding model or LLM requires only a config change.
- AC-7: No API key or paper content is committed to the repository.

## 14. Risks and Mitigations

| Risk | Impact | Mitigation |
|---|---|---|
| PDF text extraction is poor (two-column layouts, equations) | Bad chunks, bad answers | Compare pypdf and Docling on 10 sample papers; add Docling in M5 if needed |
| LLM invents citations | Trust loss | Citation parser rejects markers that do not match retrieved chunks; faithfulness checker (M4) |
| Faithfulness checker is itself unreliable | Wrong metric | Hand-label 100 claims and report agreement (Section 11) |
| Local LLM is too slow on laptop | Poor UX | Support smaller models; allow API fallback (opt-in) |
| Scope creep into a full product | Thesis delayed | Non-goals list (Section 3) is binding for v1; new features go to Section 15 |
| Copyright of uploaded papers | Legal | Store papers locally only; never commit `data/raw/` |

## 15. Future Work (v2+)

- Live search of arXiv and Semantic Scholar, with deduplication against the local library.
- Knowledge graph of papers, authors, and methods (connects to GNN interest).
- Multi-document summarization with a structured table output.
- Active learning: the user's corrections to labels improve the faithfulness checker.
- Research-specific embeddings evaluated on a domain benchmark (e.g., biomedical text for AI-for-healthcare work).

## 16. Open Questions

1. Which LLM will be the default: a local model via Ollama (which size on your machine?), or a hosted API?
2. What is the first corpus? (Which 20 papers, and do you have the rights to store them locally?)
3. Should the faithfulness checker use an LLM judge, an NLI model, or both for the thesis comparison?
4. Is a web UI needed for the first demo, or is the CLI and API enough until M6?

## 17. Glossary

- **RAG:** Retrieval-augmented generation. The LLM answers from retrieved text, not only from its memory.
- **Chunk:** A passage of a document stored and embedded as one unit.
- **Recall@k:** Share of queries whose relevant document appears among the top k results.
- **MRR:** Mean reciprocal rank. Rewards placing the first relevant result near the top.
- **Faithfulness:** Whether each claim in an answer is supported by its cited source.
- **Reranker:** A model that rescores retrieved candidates using the query and each passage together.
