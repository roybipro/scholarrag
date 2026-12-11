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
| M4 Faithfulness | FR-24..27 | LLM judge, NLI checker (FR-27) and validation tooling done; **your 100 hand labels still to do** |
| M5 Quality upgrades | FR-4, 9 sections, FR-14 hybrid, FR-15 rerank, FR-16 filters, FR-23 threshold | done: section-aware chunking, `sweep` / `compare` / `calibrate`; **your gold-set comparison still to do** |
| M6 API + UI | FR-34, FR-22, FR-35 | done: streaming API, web chat with source viewer, paper library, paper comparison (US-6), paper summaries (US-7) |
| M7 Research write-up | ablation study, error analysis | tooling done: `ablate`, `errors`, `report`; **your runs and interpretation still to do** |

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

Optional, for scanned PDFs (OCR, see Usage):

```bash
pip install -e ".[ocr]"    # pypdfium2 + pytesseract
brew install tesseract     # or: apt install tesseract-ocr (the binary must be on PATH)
```

## Usage

```bash
cp ~/papers/*.pdf data/raw/
scholarrag ingest data/raw/ --tag thesis        # idempotent; duplicates & bad files are skipped
scholarrag docs                                  # list doc IDs, years, tags
scholarrag edit d_3f2a9c1b7e44 --year 2023 -t rag -t hallucination
scholarrag edit d_3f2a9c1b7e44 -a "Jane Doe" -a "John Smith" --venue "Journal of Examples" --doi 10.1000/xyz123

scholarrag ask "Does hybrid retrieval improve recall over dense retrieval?"
scholarrag ask "..." --mode hybrid --tag rag -k 8 --json
scholarrag ask "..." --no-check                  # skip the faithfulness pass (faster)
scholarrag ask "..." --section method -s results # only search those sections
scholarrag summarize d_3f2a9c1b7e44              # one cited summary per paper
scholarrag summarize --tag thesis -n 6           # every indexed paper tagged thesis, 6 passages each

scholarrag serve                                 # REST API at http://127.0.0.1:8000/docs
```

Supported inputs: `.pdf`, `.md`, `.markdown`, `.txt` and `.tex`. Folder ingest searches
recursively and ignores other files; the web UI and `POST /documents` reject other types (HTTP 415).
Text formats have no pages, so the whole file counts as page 1 and citations show `p. 1`.
Markdown takes the title from front matter `title:` or the first `# ` heading, and the year
from `year:` or `date:`. LaTeX takes the title from `\title` and the year from `\date`, and
`\section` / `\subsection` become numbered headings. This is a light regex conversion, not a
full TeX parser: macros you define yourself are dropped.

BibTeX: put `.bib` files anywhere under the folder you pass to `scholarrag ingest`, or upload one
in the web Library (`POST /documents`), which links it against papers already in the library and
keeps a copy in `data/raw/`. After the papers are added, each entry is linked to a paper that has no entry yet (FR-6). Matching tries
the DOI first (the entry's DOI against a DOI found in the paper's first-page text), then the
normalised title, then a close title match (similarity of at least 0.92; titles under 12
characters only match exactly). One entry goes to at most one paper and the reverse. A linked
paper takes the entry's title, year, authors, venue (`journal`, `booktitle` or `publisher`, or
`arXiv`) and DOI, and records the BibTeX key; each link is printed as `@ linked <doc_id> <- <key>`.
Entries that match no paper are listed on a `? no paper for BibTeX keys` line. Papers already
linked are not relinked on later ingests, so manual edits survive. Use `edit` to correct
metadata by hand: `--author` (repeatable) replaces the whole author list, and `--venue` and
`--doi` set those fields. Existing databases gain the new columns automatically on first open.
The parser covers the BibTeX that reference managers export; `@string` macros are skipped, not
expanded.

OCR (FR-5): PDF pages with no text layer are read with Tesseract when `ocr.enabled` is `true`
(or `SCHOLARRAG_OCR__ENABLED=true`). Only pages with fewer than 20 non-space characters are
OCR'd; the other pages keep their text. `ocr.language` takes Tesseract codes (default `eng`,
e.g. `eng+deu`) and `ocr.dpi` sets the render resolution (default `200`, 72–600). If OCR is off,
scanned PDFs are kept and flagged `no_text_layer`. If it is on but the `ocr` extra or the
Tesseract binary is missing, one warning is logged per ingest run and the same fallback applies.
The ingest summary gains an `ocr_used` count (documents with at least one OCR'd page), and web
uploads note when a paper's text came from OCR.

Papers added as `no_text_layer` before OCR was on are not fixed by re-ingesting (the file is
skipped as a duplicate) or by `index --rechunk`. Use `scholarrag ocr` instead: it OCRs and
indexes them, keeps their document IDs, and replaces the title only if it was the file-name
fallback. It needs `ocr.enabled: true`, the `ocr` extra and Tesseract, and exits with a message
otherwise. A paper that is only partly scanned counts as indexed (its text pages are searchable),
so `scholarrag ocr` skips it; run `scholarrag index --rechunk` with OCR on to add its scanned
pages. Limits: `ocr.max_pages` (default `200` per document; later pages stay without text)
and `ocr.timeout_s` (default `60` s per page). Rendered pages are capped at 8000 px per side.

OCR provenance: every chunk records whether its text came from OCR (`ocr: true`) or from the PDF
text layer. The flag is per page, so a paper with some scanned pages flags only the chunks from
those pages. `ocr` appears on retrieved passages and on each citation in `POST /query` responses,
and the CLI prints `[OCR]` after the page number in the Sources list. A flagged quote may contain
recognition errors, so check it against the page. Existing libraries upgrade automatically (the
column is added with default `false`). Papers OCR'd before this change are not flagged until you
run `scholarrag index --rechunk` with `ocr.enabled: true`, or `scholarrag ocr` for papers still
marked `no_text_layer`.

### REST API

Every `POST`, `PATCH` and `DELETE` request must send the header `x-scholarrag-client` (any value), or the API returns 403. This blocks cross-site request forgery: a site you visit cannot make your browser upload, edit or delete papers, because a custom header is only sent cross-origin after a CORS preflight, and that passes only for origins in `api.cors_origins`. If the web UI runs on another origin, add it to `api.cors_origins`. Requests without an `Origin` header (curl, scripts) need only the header.

### Comparing papers (`POST /compare`)

Asks the same question about one dimension of each paper, one paper at a time. Retrieval is
limited to that paper, so every answer cites only its own paper. The response has the same
`QueryResponse` body as `POST /query` for each paper. The API must be running (`scholarrag serve`). The web UI's Compare page uses this endpoint.
This is separate from the `scholarrag compare` CLI command, which compares evaluation runs.

```bash
curl -s -X POST http://127.0.0.1:8000/compare \
  -H "Content-Type: application/json" \
  -H 'x-scholarrag-client: cli' \
  -d '{
        "doc_ids": ["d_3f2a9c1b7e44", "d_8b1e0a6c2f97"],
        "dimension": "evaluation metric",
        "top_k": 5,
        "check": true
      }'
```

- `doc_ids`: 2 to 10 IDs (duplicates are dropped; IDs are listed by `scholarrag docs`).
- `dimension`: 1 to 200 characters, e.g. `dataset`. The question sent for each paper is
  `What does this paper report about {dimension}?`.
- `top_k` (optional, 1 to 50): chunks retrieved per paper. Omit it to use the configured value.
- `check` (optional): run the faithfulness check. Omit it to use `faithfulness.enabled`.

Trimmed response shape:

```json
{
  "dimension": "evaluation metric",
  "question": "What does this paper report about evaluation metric?",
  "papers": [
    {
      "doc_id": "d_3f2a9c1b7e44",
      "title": "...",
      "response": {
        "question": "What does this paper report about evaluation metric?",
        "answer": "... [1]",
        "refused": false,
        "citations": [{"index": 1, "doc_id": "d_3f2a9c1b7e44", "title": "...", "page": 4, "chunk_id": "...", "quote": "..."}],
        "claims": [...],
        "faithfulness": 1.0,
        "retrieved_chunks": [...],
        "latency_ms": {...}
      }
    }
  ]
}
```

Errors:

| Status | Cause |
|---|---|
| 422 | `dimension` is blank, fewer than two distinct `doc_ids`, or a field is out of range |
| 404 | A `doc_id` is not in the library (`no document <id>`) |
| 503 | The LLM call failed |
| 409 | The stored index was built with a different embedding model; run `scholarrag index` |

### Summarizing papers (`POST /summarize`)

Writes one summary per paper, with the same citation format as an answer: each sentence ends
with `[n]` markers that point to passages of that paper, and the faithfulness check runs on it
when enabled. Each paper is summarized on its own, so citations never point to another paper.
The API must be running (`scholarrag serve`). `scholarrag summarize` does the same from the CLI.

Passages are not picked by similarity search, since a summary request matches no passage in
particular. Up to `passages` passages (default 10) are spread over the paper: its first and
last passages, then one per section in turn, so a long method section cannot crowd out the
results. Within a section they are evenly spaced. References, acknowledgments and appendices
are left out unless the paper has nothing else.

A summary reads a sample of the paper, not all of it. `passages_read` is the number of passages
the summary was based on, and `passages_total` is the number of passages the paper has.

```bash
curl -s -X POST http://127.0.0.1:8000/summarize \
  -H "Content-Type: application/json" \
  -H 'x-scholarrag-client: cli' \
  -d '{
        "doc_ids": ["d_3f2a9c1b7e44", "d_8b1e0a6c2f97"],
        "passages": 10,
        "check": true
      }'
```

- `doc_ids`: 1 to 10 IDs (duplicates are dropped; IDs are listed by `scholarrag docs`).
- `passages` (optional, 1 to 50): passages read per paper. Omit it to use 10.
- `check` (optional): run the faithfulness check. Omit it to use `faithfulness.enabled`.

The response is a `papers` list. Each item has `doc_id`, `title`, `passages_read`,
`passages_total` and a `response` with the same `QueryResponse` body as `POST /query`.

Errors:

| Status | Cause |
|---|---|
| 422 | A field is out of range, `doc_ids` is empty or has more than 10 IDs, or a paper has no searchable text (a scan; see OCR) |
| 404 | A `doc_id` is not in the library (`no document <id>`) |
| 503 | The LLM call failed |

### Web UI (M6)

```bash
scholarrag serve                      # terminal 1: the API on :8000
cd web && npm install && npm run dev  # terminal 2: the UI on http://localhost:3000
```

- **Ask:** answers stream in as they are written, with numbered citations. The cited passages
  appear in the margin with the quoted span highlighted. Click a number to jump to its
  passage, expand the surrounding text, or open the PDF at that page. Once the check
  finishes, unsupported claims get a red wavy underline and partly supported ones a
  dotted underline (FR-26), with the judge's reason one click away. "Search in" restricts
  retrieval to one section type.
- **Compare:** pick 2 to 10 searchable papers and a topic (e.g. `dataset`). Each paper gets
  its own cited answer, with its sources. **Copy as table** copies a Markdown table with one
  row per paper; claims that failed the check keep a note such as "(not supported by source)".
- **Library:** upload papers (PDF, Markdown, LaTeX, text), edit titles, years and tags, delete papers, rebuild the index. **Summarize** on a searchable paper opens a cited summary under its row, with its sources.
- Set `NEXT_PUBLIC_API_URL` (see `web/.env.example`) if the API is not on
  `127.0.0.1:8000`. The API only accepts browser requests from `api.cors_origins`.

Streaming API: `POST /query/stream` returns server-sent events: `retrieved` (sources), then
`token` deltas, `checking` while claims are verified, and `done` with the same body as
`POST /query`, or `error`. Other endpoints the UI uses: `GET /chunks/{id}?context=1`,
`GET /documents/{id}/pdf`, `PATCH /documents/{id}`.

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

### Measuring improvements (M5)

M5's exit criterion is a *measured* improvement over the M3 baseline on your gold set.
Compare variants on the same questions, so every difference is paired per question:

```bash
# 1. Retrieval variants on one index (presets: dense, hybrid, dense-rerank, hybrid-rerank;
#    custom: name:section.key=value,...). The first variant is the baseline.
scholarrag sweep gold/questions.jsonl -v dense -v hybrid -v hybrid-rerank -v k8:retrieval.top_k=8

# 2. Chunking changes the index, so re-chunk and run again (document IDs stay the same).
scholarrag eval gold/questions.jsonl --name fixed
scholarrag index --rechunk --strategy section    # then set chunking.strategy in your config
scholarrag eval gold/questions.jsonl --name section

# 3. Paired report: what changed, deltas, 95% CIs, p-values, biggest per-question changes.
scholarrag compare <fixed-run> <section-run> -o docs/m5-section-vs-fixed.md

# 4. Refusal threshold (FR-23) from the gold set's not-in-corpus questions.
scholarrag calibrate <run>
```

- **Sections (FR-4, FR-9).** Headings are detected for numbered ("3.2 Training"), roman
  ("IV. RESULTS"), unnumbered ("Related Work") and appendix ("A Proofs") styles. Every chunk
  stores its top-level section, under both chunking strategies; `chunking.strategy: section`
  also stops chunks from spanning headings. Use `chunking.exclude_sections: [references]` to
  drop reference lists from the index.
- **Significance.** `compare` uses a paired randomisation test and a bootstrap CI. With
  ~12 questions, even a +0.1 MRR gain is usually not significant (p ≈ 0.5), which is why the
  PRD asks for about 50.
- **Provenance.** The index records the chunking config that made its chunks, and each run's
  `config.yaml` reports that config, not whatever the YAML says now. Ingesting under a
  different chunking config marks the index as mixed, and `eval` warns about it until you run
  `index --rechunk`.
- **Threshold.** With `bge-small`, top cosine scores for off-topic questions can reach
  ~0.74 while answerable ones start around 0.72, so the two ranges overlap. `calibrate`
  reports when no clean cut exists. The LLM's own refusal then handles the remaining cases,
  and the threshold only saves LLM calls on clearly off-topic questions.

### Results section draft (M7)

```bash
# Every chunking x retrieval combination, one eval run each. Chunking strategies other
# than your current one are built in scratch copies; your own index is not touched.
scholarrag ablate gold/questions.jsonl -c fixed -c section \
    -v dense -v hybrid -v hybrid-rerank --generate --name thesis

# Draft the results section: setup facts, tables with 95% CIs, Holm-corrected tests
# against the baseline (the first combination), error analysis, per-tag breakdown.
scholarrag report --ablation <id> -o docs/results.md --latex docs/results-tables.tex

# Where one run fails, question by question.
scholarrag errors <run> -o docs/errors-<run>.md
```

- Each question in `errors` is assigned to the earliest stage that failed:
  `retrieval_miss`, then `false_refusal`, `unfaithful`, `invalid_citation`; correct ones
  are `correct` or `ranked_low`. Not-in-corpus questions are `correct_refusal` or
  `answered_out_of_corpus`. Gold `tags` (e.g. factual, comparison) give the per-tag tables.
- The draft states setup facts from the runs' configs and leaves interpretation as `TODO`
  lines. It contains no paper text, so it is safe to commit. `errors` lists generated claims
  that the judge rejected; check those before sharing.
- `report run-a run-b ...` works on any runs on the same gold set, not just ablations.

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
- `eval --generate` stores the full text of each cited passage in `results.jsonl` (the `text` key), as the judge saw it. `claims export` uses that text, so the labeller and `claims rejudge` see the same passages even after `index --rechunk`; chunk IDs are reused, so reading from the library could show different text. Runs made before this change have no stored text, and export falls back to the current library, which is only accurate if nothing was re-chunked since. Re-run `eval --generate` to get snapshots.
- `--stratify` balances the sample across the judge's labels so rare `unsupported` cases are
  represented; say so when reporting, since it changes the class mix.
- Binary κ (supported vs not) is the one that matters for the faithfulness score; 3-way κ
  also tests the partial / unsupported distinction.
- Set `faithfulness.model` in the config to judge with a different model than the generator.
- The label file contains paper text, so it lives in git-ignored `data/labels/`. The
  agreement report has no paper text and is safe to commit.

### NLI faithfulness checker (FR-27)

`faithfulness.checker` is `llm` by default. Set it to `nli` to label claims with a local NLI
cross-encoder instead. It makes no LLM calls, so it is cheap enough to run on every answer.

```bash
SCHOLARRAG_FAITHFULNESS__CHECKER=nli scholarrag ask "..."   # or set checker: nli in the config
```

- `faithfulness.nli_model` (default `cross-encoder/nli-deberta-v3-xsmall`) is downloaded on
  first use, like the embedding model.
- Each cited passage is scored on its own. A claim with several citations also gets their
  concatenation scored. The best entailment probability decides the label: at least
  `nli_supported` (0.5) is `supported`, at least `nli_partial` (0.2) is `partially_supported`,
  otherwise `unsupported`.
- The model misses claims stated word for word once other sentences surround them, so every
  passage is also scored in windows of 1 to 3 consecutive sentences. A window can lose the
  context that makes a claim false ("It is often believed that X. We found otherwise."), so a
  passage's windows count only if their best entailment probability is higher than the best
  contradiction probability among them.
- This trades some strictness for far fewer missed claims. On 157 synthetic claims
  written for this check, over 14 passages of about 600 to 900 characters (default model and
  thresholds; not the thesis hand labels):

  | | Whole passages only | With sentence windows |
  |---|---|---|
  | True claims labelled `supported` | 10 / 78 | 63 / 78 |
  | False claims labelled `supported` | 0 / 79 | 7 / 79 |
  | Time per claim, one cited passage (laptop) | ~0.06 s | ~0.3 s |

  The false accepts are mostly statements the passage reports only to reject ("The vendor states
  that ..."), or a number credited to the wrong system. The set was written to include such
  traps, so treat these as a comparison, not as error rates on real answers. Labels made with
  whole passages only are not comparable: run `claims rejudge --nli` again.
- NLI scores sit close to 0 or 1, so one false half used to sink a whole compound claim. A claim
  that is not supported as a whole is now split at semicolons and at `and`, `but`, `while`,
  `whereas` and `although`, each part is scored, and the claim is `partially_supported` if any
  part is supported (the rationale reports e.g. `1 of 2 parts supported`). Supported claims are
  never split, and pieces under 3 words are not split off, so `BLEU and ROUGE` stays whole.
  The split is a word-based heuristic: a noun list with a long tail ("English and German data
  for ten days") can still be cut, which only matters when the whole claim already failed.
- To compare the two judges on your hand labels, label the same claims with NLI, then compare
  kappas:

```bash
scholarrag claims rejudge --nli                              # NLI labels on data/labels/claims.jsonl
scholarrag claims agreement -o docs/faithfulness-validation.md   # kappa per judge
```

`--model` with `--nli` sets the NLI model instead of an LLM. As above, report agreement with
your hand labels before quoting any faithfulness number from either judge.

## Configuration

All settings live in [`configs/default.yaml`](configs/default.yaml). Precedence:
CLI flags > `SCHOLARRAG_*` env vars > YAML. Nested keys use `__`:

```bash
SCHOLARRAG_RETRIEVAL__TOP_K=8 SCHOLARRAG_EMBEDDING__MODEL=BAAI/bge-base-en-v1.5 scholarrag index
scholarrag --config configs/my-experiment.yaml eval gold/questions.jsonl
```

Changing the embedding model requires `scholarrag index` (the stored index records which
model built it and refuses to mix them). The document registry is kept.

### Hosted LLMs (no local model needed)

Only the LLM needs to change; embeddings (`bge-small`) stay local, since they are small and
run fine on a CPU. Any OpenAI-compatible API works, with presets for providers that have
free tiers:

| `llm.provider` | Key variable | Model IDs |
|---|---|---|
| `groq` | `GROQ_API_KEY` | https://console.groq.com/docs/models |
| `gemini` | `GEMINI_API_KEY` | https://ai.google.dev/gemini-api/docs/models |
| `openrouter` | `OPENROUTER_API_KEY` | https://openrouter.ai/models?max_price=0 (free models) |
| `cerebras` | `CEREBRAS_API_KEY` | https://inference-docs.cerebras.ai/models/overview |
| `mistral` | `MISTRAL_API_KEY` | https://docs.mistral.ai/getting-started/models/ |
| `anthropic` | `ANTHROPIC_API_KEY` | Claude models (paid) |
| `openai` | `OPENAI_API_KEY` | any OpenAI-compatible URL via `llm.api_base_url` (also local LM Studio / vLLM) |

```bash
cp .env.example .env    # then fill in, e.g.:
#   SCHOLARRAG_LLM__PROVIDER=groq
#   SCHOLARRAG_LLM__MODEL=<a model ID from the provider's list>
#   GROQ_API_KEY=...
scholarrag check-llm    # one tiny request: checks the key, model and endpoint
```

- **Free tiers change often** (models come and go, limits move), so pick the model ID from
  the provider's current list rather than from old blog posts. Prefer an instruction-tuned
  model of roughly 8B parameters or larger; very small models cite poorly.
- **Rate limits.** An answer plus claim checks is about 5 requests, so a 50-question
  `eval --generate` is around 250–300 requests and an ablation is several times that. The
  client retries on 429 and 5xx with backoff (honouring `Retry-After`, `llm.max_retries`).
  To spread the load, put the judge on another provider
  (`SCHOLARRAG_FAITHFULNESS__PROVIDER=gemini`, `..._MODEL=...`), which also stops the
  generator grading its own answers. Retrieval-only evals and ablations need no LLM at all.
- **Privacy.** The question and the retrieved passages are sent to the provider, and a
  warning is logged when a hosted provider is used. Some free tiers may use prompts to improve
  their models or let humans review them. Fine for published papers; don't use free tiers
  for unpublished drafts or confidential documents.
- **Reproducibility.** Hosted models change and few honour a seed. Record the provider and
  model ID (every run's `config.yaml` does), and report results from a single model version.
- Reasoning models that write `<think>...</think>` before answering are handled: the block is
  removed before citations are parsed.

## Layout

```
src/scholarrag/
  config.py               typed settings (YAML + env + overrides)
  ingest/                 pdf extraction, section detection, chunking, ingestion pipeline
  storage/registry.py     SQLite documents + chunks
  retrieval/              embedder, FAISS index, retriever (dense / hybrid RRF / rerank / filters)
  generation/             prompt, LLM clients, citation parser, faithfulness judge, answerer
  evaluation/             metrics, gold set, run folders, compare / sweep / calibrate,
                          claim annotation + agreement (kappa)
  api/app.py              FastAPI (incl. SSE streaming)
  cli.py                  Typer CLI
  service.py              wires components together for CLI + API
web/                      Next.js + TypeScript UI (chat, source viewer, library, compare, summaries)
```

## Development

```bash
pytest --cov      # offline: tests use a hashing embedder and a scripted fake LLM
ruff check src tests
mypy
cd web && npm test && npm run build && npm run typecheck
```

Papers (`data/`), indexes and `runs/` are git-ignored. Never commit `.env`.

Claude Code users: routine work (running tests, lint fixes, docs, new tests, small UI edits) can be
delegated to the project subagents in `.claude/agents/`. See [docs/SUBAGENTS.md](docs/SUBAGENTS.md).
