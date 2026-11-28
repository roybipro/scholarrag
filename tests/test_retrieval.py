from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from scholarrag.models import Filters
from scholarrag.retrieval.embedder import HashEmbedder
from scholarrag.retrieval.index import IndexMismatchError, VectorIndex
from scholarrag.retrieval.retriever import rrf_merge
from scholarrag.service import ScholarRAG


def _doc_id(svc: ScholarRAG, title_start: str) -> str:
    return next(d.id for d in svc.registry.list_documents() if d.title.startswith(title_start))


def test_dense_retrieval_ranks_relevant_doc_first(service: ScholarRAG) -> None:
    results = service.retriever.retrieve("message passing networks molecular properties")
    assert results[0].doc_id == _doc_id(service, "GNN")
    assert results[0].rank == 1
    assert results[0].dense_score is not None and results[0].dense_score > 0
    assert [r.rank for r in results] == list(range(1, len(results) + 1))
    assert all(r.text and r.page >= 1 for r in results)


def test_top_k_is_respected(service: ScholarRAG) -> None:
    assert len(service.retriever.retrieve("retrieval", top_k=2)) == 2


def test_filters_by_doc_tag_and_year(service: ScholarRAG) -> None:
    gnn = _doc_id(service, "GNN")
    res = service.retriever.retrieve("retrieval", filters=Filters(doc_ids=[gnn]))
    assert res and {r.doc_id for r in res} == {gnn}

    rag = _doc_id(service, "Example RAG")
    service.registry.update_document(rag, tags=["thesis"], year=2021)
    assert {r.doc_id for r in service.retriever.retrieve("x", filters=Filters(tags=["thesis"]))} \
        == {rag}
    assert {r.doc_id for r in service.retriever.retrieve("x", filters=Filters(years=[2021]))} \
        == {rag}
    assert service.retriever.retrieve("x", filters=Filters(tags=["none"])) == []


def test_hybrid_mode(service: ScholarRAG) -> None:
    service.retriever.cfg = service.retriever.cfg.model_copy(update={"mode": "hybrid"})
    results = service.retriever.retrieve("BM25 reciprocal rank fusion")
    assert results[0].doc_id == _doc_id(service, "Hybrid")
    assert results[0].score < 1.0  # RRF score, not cosine


def test_rrf_merge() -> None:
    merged = rrf_merge([["a", "b", "c"], ["b", "c", "d"]], k=60)
    order = [x for x, _ in merged]
    assert order[0] == "b"
    assert set(order) == {"a", "b", "c", "d"}


def test_index_roundtrip_and_mismatch(tmp_path: Path) -> None:
    emb = HashEmbedder(dim=16)
    idx = VectorIndex(16, emb.name)
    idx.add(["a", "b"], emb.embed_documents(["alpha beta", "gamma delta"]))
    idx.save(tmp_path, "t")
    loaded = VectorIndex.load(tmp_path, "t", emb.name)
    assert loaded is not None and loaded.chunk_ids == ["a", "b"]
    assert loaded.search(emb.embed_query("gamma"), 1)[0][0] == "b"
    with pytest.raises(IndexMismatchError):
        VectorIndex.load(tmp_path, "t", "other-model")
    assert VectorIndex.load(tmp_path, "missing", emb.name) is None


def test_index_remove(tmp_path: Path) -> None:
    idx = VectorIndex(4, "m")
    idx.add(["a", "b", "c"], np.eye(3, 4, dtype=np.float32))
    assert idx.remove(["b"]) == 1
    assert idx.chunk_ids == ["a", "c"]
    assert idx.search(np.array([[0, 0, 1, 0]], dtype=np.float32), 1)[0][0] == "c"
    assert idx.remove(["zzz"]) == 0


def test_delete_document_removes_from_index(service: ScholarRAG) -> None:
    gnn = _doc_id(service, "GNN")
    before = len(service.index)
    assert service.delete_document(gnn)
    assert len(service.index) < before
    assert all(r.doc_id != gnn for r in service.retriever.retrieve("message passing molecules"))
    assert not service.delete_document(gnn)


def test_rebuild_and_reload(service: ScholarRAG, make_service) -> None:  # type: ignore[no-untyped-def]
    n = service.rebuild_index()
    assert n == len(service.index)
    fresh: ScholarRAG = make_service()
    assert len(fresh.index) == n  # loaded from disk, not re-embedded


def test_retrieval_is_deterministic(service: ScholarRAG) -> None:
    a = service.retriever.retrieve("grounded generation faithfulness")
    b = service.retriever.retrieve("grounded generation faithfulness")
    assert [r.chunk_id for r in a] == [r.chunk_id for r in b]
