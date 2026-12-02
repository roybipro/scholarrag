"""Claim annotation set for validating the faithfulness checker (M4, PRD section 11).

Workflow:
  1. `scholarrag eval gold.jsonl --generate`       -> runs with judged claims
  2. `scholarrag claims export runs/<id> ...`       -> sample N claims into a label file
  3. `scholarrag claims label <file>`               -> human labels, blind to the judge
  4. `scholarrag claims rejudge <file> --model X`   -> (optional) more judges, same claims
  5. `scholarrag claims agreement <file>`           -> Cohen's kappa + confusion matrix

The label file contains paper passages, so it lives under data/ (git-ignored) by default.
"""

from __future__ import annotations

import hashlib
import json
import os
import random
from collections import defaultdict
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field

from scholarrag.generation.faithfulness import FaithfulnessChecker
from scholarrag.models import Claim, RetrievedChunk
from scholarrag.storage.registry import Registry

HumanLabel = Literal["supported", "partially_supported", "unsupported"]
JUDGED_LABELS: tuple[HumanLabel, ...] = ("supported", "partially_supported", "unsupported")
DEFAULT_LABEL_FILE = Path("data/labels/claims.jsonl")


class Passage(BaseModel):
    chunk_id: str
    title: str
    page: int
    text: str


class LabelItem(BaseModel):
    id: str
    run_id: str
    question_id: str | None
    question: str
    claim: str
    passages: list[Passage]
    auto_labels: dict[str, str] = Field(default_factory=dict)  # judge name -> label
    human_label: HumanLabel | None = None
    skipped: bool = False  # human could not decide (e.g. garbled passage)
    note: str | None = None


def _item_id(claim: str, chunk_ids: Sequence[str]) -> str:
    key = claim.strip().lower() + "|" + "|".join(sorted(chunk_ids))
    return "cl_" + hashlib.sha256(key.encode()).hexdigest()[:12]


def collect_claims(run_dirs: Iterable[Path], registry: Registry) -> list[LabelItem]:
    """All cited, judged claims from generation runs, deduplicated by (claim, passages).

    Passage text comes from the snapshot the run stored with each citation, which is what the
    judge saw. Runs from before snapshots fall back to the registry, which is only right if
    the library has not been re-chunked since (chunk IDs are reused for different text).
    """
    items: dict[str, LabelItem] = {}
    for run_dir in run_dirs:
        results = run_dir / "results.jsonl"
        if not results.exists():
            raise FileNotFoundError(f"no results.jsonl in {run_dir}")
        for line in results.read_text().splitlines():
            if not line.strip():
                continue
            row: dict[str, Any] = json.loads(line)
            if "citations" not in row:
                continue  # retrieval-only run, or a run from before citations were stored
            by_index: dict[int, dict[str, Any]] = {c["index"]: c for c in row["citations"]}
            judge = row.get("judge") or "judge"
            for claim in row.get("claims", []):
                if claim.get("label") in (None, "no_citation"):
                    continue
                cited = [by_index[n] for n in claim["citations"] if n in by_index]
                chunk_ids = [c["chunk_id"] for c in cited]
                passages = _passages(cited, registry)
                if not chunk_ids or passages is None:
                    continue  # document deleted since an old (snapshot-less) run
                item_id = _item_id(claim["text"], chunk_ids)
                existing = items.get(item_id)
                if existing is None:
                    items[item_id] = LabelItem(
                        id=item_id,
                        run_id=run_dir.name,
                        question_id=row.get("id"),
                        question=row["question"],
                        claim=claim["text"],
                        passages=passages,
                        auto_labels={judge: claim["label"]},
                    )
                else:
                    existing.auto_labels.setdefault(judge, claim["label"])
    return list(items.values())


def _passages(cited: Sequence[dict[str, Any]], registry: Registry) -> list[Passage] | None:
    """Passages for cited chunks: the run's snapshot when present, else the registry."""
    missing = [c["chunk_id"] for c in cited if "text" not in c]
    chunks = registry.get_chunks(missing) if missing else {}
    out = []
    for c in cited:
        if "text" in c:
            out.append(Passage(chunk_id=c["chunk_id"], title=c["title"], page=c["page"],
                               text=c["text"]))
            continue
        chunk = chunks.get(c["chunk_id"])
        if chunk is None:
            return None
        doc = registry.get_document(chunk.doc_id)
        out.append(Passage(chunk_id=chunk.id, title=doc.title if doc else chunk.doc_id,
                           page=chunk.page, text=chunk.text))
    return out


def sample_items(
    items: Sequence[LabelItem], n: int, seed: int = 42, stratify_by: str | None = None
) -> list[LabelItem]:
    """Random sample of n items. With `stratify_by=<judge>`, balance across that judge's labels
    so kappa is estimated on every class. Stratifying over-represents rare labels relative
    to real answers, so report it alongside the numbers."""
    rng = random.Random(seed)
    pool = sorted(items, key=lambda i: i.id)  # deterministic regardless of input order
    if n >= len(pool):
        rng.shuffle(pool)
        return pool
    if stratify_by is None:
        return rng.sample(pool, n)
    groups: dict[str, list[LabelItem]] = defaultdict(list)
    for item in pool:
        groups[item.auto_labels.get(stratify_by, "?")].append(item)
    for g in groups.values():
        rng.shuffle(g)
    chosen: list[LabelItem] = []
    while len(chosen) < n:  # round-robin, so small groups are taken whole
        for key in sorted(groups):
            if groups[key] and len(chosen) < n:
                chosen.append(groups[key].pop())
    rng.shuffle(chosen)
    return chosen


def load_items(path: Path) -> list[LabelItem]:
    return [
        LabelItem.model_validate_json(line)
        for line in path.read_text().splitlines()
        if line.strip()
    ]


def save_items(path: Path, items: Sequence[LabelItem]) -> None:
    """Atomic write, so a crash mid-labelling never corrupts hand labels."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w") as f:
        for item in items:
            f.write(item.model_dump_json() + "\n")
        f.flush()
        os.fsync(f.fileno())
    tmp.replace(path)


def rejudge(items: Sequence[LabelItem], checker: FaithfulnessChecker) -> int:
    """Label every item with another judge, stored under `checker.name`. Returns count."""
    for item in items:
        chunks = [
            RetrievedChunk(
                chunk_id=p.chunk_id, doc_id="", title=p.title, page=p.page,
                text=p.text, score=0.0, rank=i,
            )
            for i, p in enumerate(item.passages, start=1)
        ]
        claim = Claim(text=item.claim, citations=list(range(1, len(chunks) + 1)))
        labelled = checker.label([claim], chunks)[0]
        item.auto_labels[checker.name] = labelled.label or "unsupported"
    return len(items)


def judges_in(items: Sequence[LabelItem]) -> list[str]:
    return sorted({j for i in items for j in i.auto_labels})
