"""Retrieval metrics (FR-29). Ranks are chunk positions in the retrieved list."""

from __future__ import annotations

from collections.abc import Sequence


def first_hit_rank(retrieved_docs: Sequence[str], expected: Sequence[str]) -> int | None:
    """1-based rank of the first retrieved chunk that belongs to an expected doc."""
    wanted = set(expected)
    for rank, doc in enumerate(retrieved_docs, start=1):
        if doc in wanted:
            return rank
    return None


def recall_at_k(retrieved_docs: Sequence[str], expected: Sequence[str], k: int) -> float:
    """1.0 if at least one expected doc appears in the top k (PRD section 11 definition)."""
    rank = first_hit_rank(retrieved_docs, expected)
    return 1.0 if rank is not None and rank <= k else 0.0


def doc_coverage_at_k(retrieved_docs: Sequence[str], expected: Sequence[str], k: int) -> float:
    """Share of expected docs found in the top k (useful for multi-paper questions)."""
    if not expected:
        return 0.0
    return len(set(expected) & set(retrieved_docs[:k])) / len(set(expected))


def reciprocal_rank(retrieved_docs: Sequence[str], expected: Sequence[str]) -> float:
    rank = first_hit_rank(retrieved_docs, expected)
    return 0.0 if rank is None else 1.0 / rank


def mean(values: Sequence[float]) -> float | None:
    return round(sum(values) / len(values), 4) if values else None
