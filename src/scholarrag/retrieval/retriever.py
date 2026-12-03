"""Dense / hybrid (BM25 + dense, RRF) retrieval with optional reranking and filters.

FR-13..17. Scores returned are cosine (dense), RRF (hybrid) or cross-encoder (reranked);
`dense_score` always carries the cosine similarity so FR-23 thresholds stay comparable.
"""

from __future__ import annotations

import re
from typing import Any

import numpy as np

from scholarrag.config import RerankConfig, RetrievalConfig
from scholarrag.ingest.sections import section_matches
from scholarrag.logs import StageTimer
from scholarrag.models import Chunk, DocumentInfo, Filters, RetrievedChunk
from scholarrag.retrieval.embedder import Embedder
from scholarrag.retrieval.index import VectorIndex
from scholarrag.storage.registry import Registry

_TOKEN = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> list[str]:
    return _TOKEN.findall(text.lower())


def rrf_merge(rankings: list[list[str]], k: int = 60) -> list[tuple[str, float]]:
    """Reciprocal Rank Fusion: score(d) = sum over rankings of 1 / (k + rank)."""
    scores: dict[str, float] = {}
    for ranking in rankings:
        for rank, item in enumerate(ranking, start=1):
            scores[item] = scores.get(item, 0.0) + 1.0 / (k + rank)
    return sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))


class BM25Store:
    def __init__(self, chunks: list[Chunk]) -> None:
        from rank_bm25 import BM25Okapi

        self.chunk_ids = [c.id for c in chunks]
        self._bm25: Any = BM25Okapi([tokenize(c.text) for c in chunks]) if chunks else None

    def search(self, query: str, k: int) -> list[str]:
        if self._bm25 is None:
            return []
        scores = np.asarray(self._bm25.get_scores(tokenize(query)))
        # Descending score, ties broken by insertion order (stable and deterministic).
        order = np.lexsort((np.arange(len(scores)), -scores))[:k]
        return [self.chunk_ids[i] for i in order if scores[i] > 0]


class Retriever:
    def __init__(
        self,
        registry: Registry,
        index: VectorIndex,
        embedder: Embedder,
        cfg: RetrievalConfig,
        rerank_cfg: RerankConfig,
    ) -> None:
        self.registry = registry
        self.index = index
        self.embedder = embedder
        self.cfg = cfg
        self.rerank_cfg = rerank_cfg
        self._bm25: BM25Store | None = None
        self._reranker: Any = None

    def invalidate(self) -> None:
        """Call after the corpus changes so BM25 is rebuilt lazily."""
        self._bm25 = None

    def _allowed_docs(self, filters: Filters, docs: dict[str, DocumentInfo]) -> set[str] | None:
        if not (filters.doc_ids or filters.years or filters.tags):
            return None
        allowed = set(docs)
        if filters.doc_ids:
            allowed &= set(filters.doc_ids)
        if filters.years:
            allowed &= {d for d, info in docs.items() if info.year in filters.years}
        if filters.tags:
            wanted = set(filters.tags)
            allowed &= {d for d, info in docs.items() if wanted & set(info.tags)}
        return allowed

    def retrieve(
        self,
        question: str,
        top_k: int | None = None,
        filters: Filters | None = None,
        timer: StageTimer | None = None,
    ) -> list[RetrievedChunk]:
        timer = timer or StageTimer()
        top_k = top_k or self.cfg.top_k
        filters = filters or Filters()
        docs = {d.id: d for d in self.registry.list_documents()}
        allowed = self._allowed_docs(filters, docs)
        if allowed is not None and not allowed:
            return []

        sections = filters.sections

        def keep(cid: str) -> bool:
            chunk = meta.get(cid)
            return (
                chunk is not None
                and (allowed is None or chunk.doc_id in allowed)
                and (not sections or section_matches(chunk.section, sections))
            )

        n_cand = max(self.cfg.candidates, top_k)
        with timer.stage("retrieve"):
            # With filters, search everything (flat index, cheap at 10k chunks) then filter.
            k_search = n_cand if filters.is_empty() else len(self.index)
            qvec = self.embedder.embed_query(question)
            dense = self.index.search(qvec, k_search)
            meta = self.registry.get_chunks([cid for cid, _ in dense])
            if not filters.is_empty():
                dense = [(c, s) for c, s in dense if keep(c)]
            dense = dense[:n_cand]
            dense_scores = dict(dense)

            if self.cfg.mode == "hybrid":
                if self._bm25 is None:
                    self._bm25 = BM25Store(self.registry.all_chunks())
                # Like the dense side: only the top candidates unless filters may drop some.
                k_sparse = n_cand if filters.is_empty() else len(self._bm25.chunk_ids)
                sparse = self._bm25.search(question, k_sparse)
                extra = self.registry.get_chunks([c for c in sparse if c not in meta])
                meta.update(extra)
                if not filters.is_empty():
                    sparse = [c for c in sparse if keep(c)]
                fused = rrf_merge([[c for c, _ in dense], sparse[:n_cand]], self.cfg.rrf_k)
                ranked = fused[:n_cand]
            else:
                ranked = dense

        if self.rerank_cfg.enabled and ranked:
            with timer.stage("rerank"):
                ranked = self._rerank(question, ranked, meta)

        results: list[RetrievedChunk] = []
        for rank, (cid, score) in enumerate(ranked[:top_k], start=1):
            chunk = meta.get(cid)
            if chunk is None:
                continue
            doc = docs.get(chunk.doc_id)
            results.append(
                RetrievedChunk(
                    chunk_id=cid,
                    doc_id=chunk.doc_id,
                    title=doc.title if doc else chunk.doc_id,
                    page=chunk.page,
                    section=chunk.section,
                    text=chunk.text,
                    score=round(score, 6),
                    rank=rank,
                    ocr=chunk.ocr,
                    dense_score=(
                        round(dense_scores[cid], 6) if cid in dense_scores else None
                    ),
                )
            )
        return results

    def _rerank(
        self, question: str, ranked: list[tuple[str, float]], meta: dict[str, Chunk]
    ) -> list[tuple[str, float]]:
        if self._reranker is None:
            from sentence_transformers import CrossEncoder

            self._reranker = CrossEncoder(self.rerank_cfg.model)
        ids = [c for c, _ in ranked if c in meta]
        scores = self._reranker.predict([(question, meta[c].text) for c in ids])
        pairs = [(c, float(s)) for c, s in zip(ids, scores, strict=True)]
        return sorted(pairs, key=lambda kv: (-kv[1], kv[0]))
