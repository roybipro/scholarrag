# Evaluation guide: from an empty `data/raw/` to a results section

This guide walks through the evaluation workflow in order: add papers, write the gold set,
run the baseline, calibrate the refusal threshold, validate the faithfulness checker, run
the M5 comparisons and ablations, and draft the results. Every command and flag here is
taken from the current CLI. The background and targets come from `docs/PRD.md` (sections
11 and 12). Setup is in `README.md`.

Examples assume the virtualenv is active and Ollama is running with the default model:

```bash
source .venv/bin/activate
ollama serve &              # if not already running as an app
ollama pull llama3.1:8b
scholarrag check-llm        # one tiny request to the generator LLM
scholarrag check-llm --judge  # same check for the faithfulness judge
```

Run folders are written to `runs/` (`paths.runs_dir` in `configs/default.yaml`). Everything
under `data/` and `runs/` is git-ignored. Papers are copyrighted material, so keep them
local (PRD section 14).

---

## 1. Add papers

1. Copy the PDFs into `data/raw/`. Subfolders are fine. `.md`, `.markdown`, `.txt` and
   `.tex` files are accepted too; other files are ignored.
2. Ingest the folder:

   ```bash
   scholarrag ingest data/raw/
   scholarrag ingest data/raw/ --tag thesis     # optional: tag every new paper (-t is repeatable)
   ```

   Each new paper prints a line `+ <doc-id>  <title> (<pages> p, <chunks> chunks)`.
   Duplicates (same file hash) print `= duplicate`. Unreadable files print `! failed` and
   are skipped. The last line is a JSON summary.
3. Ingest also embeds the new chunks and saves the index, so no separate `index` step is
   needed for new papers. Run `scholarrag index --rechunk` only after changing the
   `chunking` config (see section 6).
4. Check the library and fix metadata where extraction got it wrong:

   ```bash
   scholarrag docs
   scholarrag edit <doc-id> --title "Exact Title" --year 2023 --venue "NeurIPS" --doi 10.xxxx/yyyy
   ```

   `edit` also takes `--tag`, `--author` (repeat for several). Repeated options replace the
   whole list.
5. Optional BibTeX: put a `.bib` file anywhere under the folder and run `ingest` again. It
   links entries to papers that have no entry yet, matched by DOI (read from the first page)
   or title. A linked paper takes the entry's title, year, authors, venue and DOI
   (`link_bibtex` in `src/scholarrag/service.py` and `src/scholarrag/ingest/pipeline.py`).
6. Scanned PDFs without a text layer need OCR: `pip install -e ".[ocr]"`, Tesseract
   installed, and `ocr.enabled: true` in the config (see `configs/default.yaml`).

The PRD target is 20 papers for the gold set (section 11).

---

## 2. Write the gold set

### 2a. Create the file

```bash
cp gold/questions.example.jsonl gold/questions.jsonl
```

`scholarrag eval`, `sweep` and `ablate` default to `gold/questions.jsonl`. Replace the
example rows entirely. The example's `d_REPLACE_*` IDs and placeholder `reference_answer`
are not real.

### 2b. Schema

One JSON object per line (JSONL). Source: `GoldItem` and `load_gold` in
`src/scholarrag/evaluation/runner.py` (lines 29-51).

| Field | Required | Type | Meaning |
|---|---|---|---|
| `id` | no | string | Question ID shown in results. If missing, it is `q` + the line number padded to 3 digits (for example `q012` for line 12). Set it yourself so IDs survive edits. |
| `question` | yes | string | The question sent to retrieval and to the LLM. |
| `expected_docs` | no (default `[]`) | list of strings | Doc IDs (`d_...`) of the papers that must be retrieved. **Non-empty = answerable. Empty `[]` = not in corpus.** A not-in-corpus question should be refused. |
| `reference_answer` | no | string | Accepted and stored, but no metric reads it. |
| `tags` | no (default `[]`) | list of strings | Labels such as `factual`, `comparison`, `not_in_corpus`. They do not change scoring. They drive the per-tag tables in `errors` and `report`. |

Other rules from `load_gold`:

- Blank lines are skipped, and lines starting with `//` are comments.
- Unknown keys are ignored.
- A malformed line stops the run with `<path>:<line>: invalid gold item: ...`.
- `expected_docs` are compared with the `doc_id` values in the index. A typo gives a miss,
  not an error.

Example rows (the doc IDs are placeholders):

```json
{"id": "q001", "question": "Does dense retrieval reduce hallucination when grounding is enforced?", "expected_docs": ["d_REPLACE_WITH_DOC_ID"], "tags": ["factual"]}
{"id": "q002", "question": "Which papers compare BM25 with dense retrieval, and which datasets do they use?", "expected_docs": ["d_REPLACE_A", "d_REPLACE_B"], "tags": ["comparison"]}
{"id": "q003", "question": "What is the boiling point of tungsten?", "expected_docs": [], "tags": ["not_in_corpus"]}
```

### 2c. Find the doc IDs

```bash
scholarrag docs          # id, year, status, chunk count, title, tags
scholarrag docs --json   # full records
```

Doc IDs are `d_` plus the first 12 hex characters of the file's SHA-256 (`doc_id_for` in
`src/scholarrag/ingest/pipeline.py`). The same file always gets the same ID, so the gold set
survives re-ingestion. Replacing a PDF with a different file gives it a new ID.

To confirm a question is answerable before you rely on it, ask it and read the sources:

```bash
scholarrag ask "Does dense retrieval reduce hallucination when grounding is enforced?"
```

### 2d. Question mix checklist

The PRD asks for 50 questions across 20 papers, covering factual lookup, comparison and
"not in corpus" cases (section 11). It does not fix the split. The counts below are the
thresholds that `scholarrag report` checks.

- [ ] 50 questions in total, written by you, drawn from the 20 papers.
- [ ] **Factual** (`tags: ["factual"]`): the answer is in one paper. `expected_docs` lists
      that paper.
- [ ] **Comparison** (`tags: ["comparison"]`): the answer needs two or more papers. List
      every paper the answer needs. A hit counts if any listed doc is retrieved in the top k
      (recall), and `coverage@k` gives the share of listed docs found.
- [ ] **Not in corpus** (`tags: ["not_in_corpus"]`, `expected_docs: []`): the topic is in
      none of the papers. Aim for at least 10. The report warns below 10
      (`src/scholarrag/evaluation/report.py`, around line 293). The PRD requires these to be
      refused (AC-3).
- [ ] At least 30 answerable questions. The report warns below 30 (report.py, around line
      290). 40 answerable plus 10 not-in-corpus clears both warnings.
- [ ] Every answerable question is checked with `scholarrag ask` against the paper.
- [ ] Do not edit the file after the baseline run. `compare` requires both runs to have the
      same question text for each ID (`src/scholarrag/evaluation/compare.py`, around line
      118). Add questions only before the first run, or start a new baseline.

Validate the file with a retrieval-only run (section 3). It fails fast on malformed lines.

---

## 3. Baseline run (M3)

```bash
scholarrag eval gold/questions.jsonl --generate --name baseline
```

`--generate` also produces answers, faithfulness and refusal metrics. Use `--generate` for
every run you plan to compare, label or put in the report. The default `--retrieval-only`
gives retrieval metrics only.

- Retrieval metrics (every run): `recall@1`, `recall@3`, `recall@5`, `recall@10`, `mrr`,
  and `coverage@<top_k>`. Recall and MRR are over answerable questions only.
- Generation metrics (`--generate`): `faithfulness`, `refusal_accuracy_not_in_corpus`,
  `false_refusal_rate`, `invalid_citation_rate`, `p95_generate_ms`.

Source: `summarise` in `src/scholarrag/evaluation/runner.py` (lines 124-148).

The command prints `metrics.json` and `Saved run to runs/<run-id>`. Each run folder has:

- `config.yaml`: the resolved config, so the run can be reproduced.
- `metrics.json`: the summary above.
- `results.jsonl`: one row per question, with retrieved chunks, answer, claims and labels.

Other eval flags, all from `scholarrag eval --help`: `--mode dense|hybrid`, `-k/--top-k N`,
`--name <suffix>`.

Keep `<run-id>` for the next sections. It is the folder name under `runs/`, for example
`runs/20261201-101500-baseline`.

Read the failures now, or come back after section 7:

```bash
scholarrag errors <run-id>
```

---

## 4. Calibrate `min_score` for refusals (FR-23)

By default `retrieval.min_score` is `null`, so no score threshold applies. The LLM's own
refusal is then the only refusal path (`_retrieve` in
`src/scholarrag/generation/answerer.py`, and `retrieval.min_score` in
`configs/default.yaml`). A set threshold makes the answerer refuse without calling the LLM
when the best dense score is below it.

1. Get a suggested value from a run that has both answerable and not-in-corpus questions:

   ```bash
   scholarrag calibrate <run-id>
   scholarrag calibrate <run-id> --json
   ```

   The output shows the top-score ranges for each group, the current and recommended
   thresholds with refusal accuracy, false refusal rate and balanced accuracy. It warns if
   the two groups overlap. It fails if the run has only one group.
2. Apply the value in `configs/default.yaml` (`retrieval.min_score`) or with an environment
   variable:

   ```bash
   SCHOLARRAG_RETRIEVAL__MIN_SCORE=<recommended-min-score> scholarrag eval gold/questions.jsonl --generate --name threshold
   ```

   Replace `<recommended-min-score>` with the value `calibrate` printed.
3. Confirm on the same questions, then check `refusal_accuracy_not_in_corpus` and
   `false_refusal_rate` in the new run's `metrics.json`. The calibration docstring warns
   that a small gold set overfits the threshold. Treat the value as a starting point and
   check it on questions you did not calibrate on.

The README notes that with `BAAI/bge-small-en-v1.5` the score ranges can overlap. In that
case the threshold mainly saves LLM calls on clearly off-topic questions.

---

## 5. Hand-label claims: LLM judge vs NLI (M4, FR-27)

The PRD requires 100 hand-labelled claims before any faithfulness number is reported
(section 11). `scholarrag claims agreement` warns below 100.

1. Make sure you have a `--generate` run (the baseline from section 3 is enough). Judge
   labels are stored in it.
2. Export a sample of judged claims into `data/labels/claims.jsonl`:

   ```bash
   scholarrag claims export runs/<run-id> --n 100 --seed 42
   ```

   - `--stratify` balances the sample across the judge's labels so rare classes appear.
     The help text and the README both say this changes the class mix, so report it.
   - Re-running with an existing file needs `--append` (add new claims) or `--force`
     (overwrite and lose labels).
   - Several run folders can be given at once.
3. Label the claims. The judge's label is hidden:

   ```bash
   scholarrag claims label
   ```

   Keys: `s` supported, `p` partially supported, `u` unsupported, `k` skip, `n` add note,
   `q` save and quit. It saves after every answer and can be resumed. Use `--relabel` to
   revisit labelled claims. Judge only from the SOURCE text, as the prompt says.
4. Add the NLI judge (FR-27) on the same claims:

   ```bash
   scholarrag claims rejudge --nli
   scholarrag claims rejudge --nli --model cross-encoder/nli-deberta-v3-xsmall   # explicit NLI model
   ```

   Without `--model`, the NLI model is `faithfulness.nli_model` from the config.
5. Optionally add a second LLM judge on the same claims. Pass `--provider` and `--model`
   explicitly (`ollama` or `anthropic`):

   ```bash
   scholarrag claims rejudge --provider ollama --model qwen2.5:14b
   ```

   Without `--nli`, `rejudge` builds the judge from the generator's `llm` settings. It does
   not use the `faithfulness.provider` / `faithfulness.model` settings that the eval-time
   judge uses. Passing both flags avoids the ambiguity.
6. Compare each judge with your labels:

   ```bash
   scholarrag claims agreement --out docs/faithfulness-validation.md
   scholarrag claims agreement --judge <judge-name> --json
   ```

   Output is Cohen's kappa, 3-way and binary, with 95% CIs, per judge. Binary kappa
   (supported vs not) is the one that matters for the faithfulness score. The judge names
   are the ones stored in `claims.jsonl`.

The label file contains paper text, so it stays in `data/labels/`. The agreement report
contains no paper text.

---

## 6. Ablations and quality upgrades (M5)

M5's exit criterion is a measured improvement over the M3 baseline on the same gold set
(PRD section 12). The M5 features are hybrid retrieval (FR-14), reranking (FR-15), section
detection and section-aware chunking (FR-4, FR-9) and the refusal threshold (FR-23).

### 6a. Retrieval variants on one index

```bash
scholarrag sweep gold/questions.jsonl --generate --name m5 \
    -v dense -v hybrid -v dense-rerank -v hybrid-rerank
```

- The first `-v` is the baseline. Presets: `dense`, `hybrid`, `dense-rerank`,
  `hybrid-rerank`.
- Custom variants use `name:section.key=value,...`, for example
  `-v k8:retrieval.top_k=8`. Only `retrieval`, `rerank`, `llm` and `faithfulness` can be
  swept on one index.
- The output table has one row per variant with a delta line against the baseline. For
  the full paired report, run `scholarrag compare <baseline-run> <variant-run>`.

### 6b. Chunking (FR-4, FR-9)

Chunking changes the index, so `sweep` cannot test it. `ablate` builds scratch indexes per
chunking strategy and leaves your own index untouched:

```bash
scholarrag ablate gold/questions.jsonl -c fixed -c section \
    -v dense -v hybrid -v hybrid-rerank --generate --name thesis
```

- Default `-v` values are `dense`, `hybrid`, `hybrid-rerank`. With the two chunkings above
  that is 6 conditions, so 6 runs of the gold set.
- Add `--keep-work` to keep the scratch indexes. The default is `--no-keep-work`.
- The command prints a table with R@1, R@5 and MRR per condition, and the ablation ID. The
  manifest is in `runs/ablations/<id>/manifest.json`.

The PRD places the full ablation study in M7 (section 12), and `ablate` is labelled M7 in
`src/scholarrag/cli.py`. It is listed here because it supports the M5 chunking comparison.

### 6c. Paired comparisons

```bash
scholarrag compare <baseline-run> <candidate-run> -o docs/m5-<name>.md
```

Deltas, 95% CIs and p-values per metric, paired by question. Both runs must be on the same
gold set. `--json` prints the same data as JSON.

### 6d. Threshold

If a candidate variant changes the retrieval scores, run `scholarrag calibrate <run-id>`
on that candidate's run too, and compare its `min_score` with the baseline one (section 4).

---

## 7. Generate the results report (M7)

Draft the results section from one ablation, or from runs on the same gold set (first run
= baseline):

```bash
scholarrag report --ablation <ablation-id> -o docs/results.md --latex docs/results-tables.tex
scholarrag report <baseline-run> <run-2> <run-3> -o docs/results.md
```

`--latex` writes booktabs tables. `report` needs faithfulness in the baseline, so use
`--generate` runs.

The draft contains:

- Setup facts from the runs' configs.
- Tables with 95% CIs, and Holm-corrected tests against the baseline.
- Error analysis.
- Per-tag breakdowns from the `tags` field.
- A `Caveats` section when there are fewer than 30 answerable or fewer than 10 not-in-corpus
  questions.
- `TODO` lines for interpretation. Fill these in by hand. The report does not write
  conclusions for you.

For each run you discuss, add the per-question error analysis:

```bash
scholarrag errors <run-id> -o docs/errors-<run-id>.md
```

Each question gets one category: `correct`, `ranked_low`, `retrieval_miss`,
`false_refusal`, `unfaithful`, `invalid_citation`, `correct_refusal` or
`answered_out_of_corpus`. Source: `CATEGORIES` in `src/scholarrag/evaluation/errors.py`.

Before you commit anything under `docs/`, check it. The report contains no paper text.
`errors` can contain generated claims the judge rejected, so review it first.

Final steps for the results section:

- [ ] Baseline (section 3) and every compared run use the same gold set and `--generate`.
- [ ] Refusal threshold chosen (section 4) and stated in the setup.
- [ ] Judge validation done (section 5): number of labelled claims, sampling flags
      (`--stratify`), and binary kappa per judge.
- [ ] Caveats in the report are either fixed (more questions) or stated in the text.
- [ ] Every `TODO` line in the draft is filled in.
