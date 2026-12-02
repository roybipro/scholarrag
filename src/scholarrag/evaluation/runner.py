"""Gold-set loading and evaluation runs saved to runs/<timestamp>/ (FR-28..31)."""

from __future__ import annotations

import json
import re
from collections.abc import Sequence
from datetime import datetime
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from scholarrag.config import Settings
from scholarrag.evaluation.metrics import (
    doc_coverage_at_k,
    first_hit_rank,
    mean,
    recall_at_k,
    reciprocal_rank,
)
from scholarrag.generation.answerer import Answerer
from scholarrag.logs import get_logger
from scholarrag.models import Citation, RetrievedChunk
from scholarrag.retrieval.retriever import Retriever

log = get_logger("eval")
KS = (1, 3, 5, 10)


class GoldItem(BaseModel):
    id: str | None = None
    question: str
    expected_docs: list[str] = Field(default_factory=list)  # empty = "not in corpus"
    reference_answer: str | None = None
    tags: list[str] = Field(default_factory=list)

    @property
    def answerable(self) -> bool:
        return bool(self.expected_docs)


def load_gold(path: Path) -> list[GoldItem]:
    items = []
    for lineno, line in enumerate(path.read_text().splitlines(), start=1):
        if not line.strip() or line.lstrip().startswith("//"):
            continue
        try:
            item = GoldItem.model_validate_json(line)
        except ValueError as exc:
            raise ValueError(f"{path}:{lineno}: invalid gold item: {exc}") from exc
        items.append(item if item.id else item.model_copy(update={"id": f"q{lineno:03d}"}))
    return items


def run_eval(
    settings: Settings,
    retriever: Retriever,
    gold: list[GoldItem],
    answerer: Answerer | None = None,
    run_name: str | None = None,
) -> tuple[Path, dict[str, Any]]:
    k_max = max(max(KS), settings.retrieval.top_k)
    results: list[dict[str, Any]] = []
    for item in gold:
        chunks = retriever.retrieve(item.question, top_k=k_max)
        docs = [c.doc_id for c in chunks]
        row: dict[str, Any] = {
            "id": item.id,
            "question": item.question,
            "tags": item.tags,
            "answerable": item.answerable,
            "expected_docs": item.expected_docs,
            "retrieved": [
                {"chunk_id": c.chunk_id, "doc_id": c.doc_id, "page": c.page,
                 "section": c.section, "score": c.score, "dense_score": c.dense_score}
                for c in chunks
            ],
            # Best cosine score in the answer's context window: what FR-23 thresholds on.
            "top_dense_score": max(
                (c.dense_score for c in chunks[: settings.retrieval.top_k]
                 if c.dense_score is not None),
                default=None,
            ),
        }
        if item.answerable:
            row["first_hit_rank"] = first_hit_rank(docs, item.expected_docs)
            row["rr"] = reciprocal_rank(docs, item.expected_docs)
            for k in KS:
                row[f"recall@{k}"] = recall_at_k(docs, item.expected_docs, k)
            row[f"coverage@{settings.retrieval.top_k}"] = doc_coverage_at_k(
                docs, item.expected_docs, settings.retrieval.top_k
            )
        if answerer is not None:
            resp = answerer.ask(item.question)
            row.update(
                answer=resp.answer,
                refused=resp.refused,
                faithfulness=resp.faithfulness,
                invalid_citations=resp.invalid_citations,
                claims=[c.model_dump() for c in resp.claims],
                # [n] in claims indexes these (the answer's own context), not `retrieved`.
                # Each carries the full passage text the judge saw, so `claims export`
                # stays faithful even after the library is re-chunked.
                citations=[_with_passage(c, resp.retrieved_chunks) for c in resp.citations],
                judge=answerer.checker.name if answerer.checker else None,
                latency_ms=resp.latency_ms,
            )
        results.append(row)
        log.info("eval_item", extra={"id": item.id, "rr": row.get("rr")})

    metrics = summarise(results, settings.retrieval.top_k)
    run_dir = save_run(settings, results, metrics, run_name)
    return run_dir, metrics


def _with_passage(c: Citation, context: Sequence[RetrievedChunk]) -> dict[str, Any]:
    row = c.model_dump()
    if 1 <= c.index <= len(context) and context[c.index - 1].chunk_id == c.chunk_id:
        row["text"] = context[c.index - 1].text
    return row


def summarise(results: list[dict[str, Any]], top_k: int) -> dict[str, Any]:
    ans = [r for r in results if r["answerable"]]
    neg = [r for r in results if not r["answerable"]]
    m: dict[str, Any] = {
        "n_questions": len(results),
        "n_answerable": len(ans),
        "n_not_in_corpus": len(neg),
        "mrr": mean([r["rr"] for r in ans]),
    }
    for k in KS:
        m[f"recall@{k}"] = mean([r[f"recall@{k}"] for r in ans])
    m[f"coverage@{top_k}"] = mean([r[f"coverage@{top_k}"] for r in ans])
    if results and "answer" in results[0]:
        faith = [r["faithfulness"] for r in ans if r.get("faithfulness") is not None]
        m["faithfulness"] = mean(faith)
        m["refusal_accuracy_not_in_corpus"] = mean([float(r["refused"]) for r in neg])
        m["false_refusal_rate"] = mean([float(r["refused"]) for r in ans])
        m["invalid_citation_rate"] = mean([float(bool(r["invalid_citations"])) for r in results])
        gen = sorted(r["latency_ms"].get("generate", 0.0) for r in results)
        if gen:
            m["p95_generate_ms"] = gen[min(len(gen) - 1, int(0.95 * len(gen)))]
    return m


def save_run(
    settings: Settings,
    results: list[dict[str, Any]],
    metrics: dict[str, Any],
    run_name: str | None = None,
) -> Path:
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    if run_name:
        run_name = re.sub(r"[^A-Za-z0-9_-]+", "-", run_name).strip("-")[:60] or None
    run_dir = settings.paths.runs_dir / (f"{stamp}-{run_name}" if run_name else stamp)
    suffix = 1
    while run_dir.exists():
        run_dir = run_dir.with_name(f"{run_dir.name}-{suffix}")
        suffix += 1
    run_dir.mkdir(parents=True)
    (run_dir / "config.yaml").write_text(settings.to_yaml())
    (run_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))
    with (run_dir / "results.jsonl").open("w") as f:
        for row in results:
            f.write(json.dumps(row, default=str) + "\n")
    log.info("eval_saved", extra={"run_dir": str(run_dir), **metrics})
    return run_dir


def load_run(runs_dir: Path, run_id: str) -> dict[str, Any] | None:
    if Path(run_id).name != run_id or run_id in {"", ".", ".."}:
        return None  # reject path traversal; run IDs are single folder names
    run_dir = runs_dir / run_id
    if not (run_dir / "metrics.json").exists():
        return None
    results_path = run_dir / "results.jsonl"
    results = (
        [json.loads(line) for line in results_path.read_text().splitlines() if line.strip()]
        if results_path.exists()
        else []
    )
    return {
        "run_id": run_id,
        "metrics": json.loads((run_dir / "metrics.json").read_text()),
        "results": results,
    }
