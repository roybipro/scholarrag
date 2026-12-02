"""PRD NFR-2: retrieval latency < 300 ms on a 10,000-chunk corpus (LLM generation excluded)."""

from __future__ import annotations

import random
import statistics
import time
from pathlib import Path

import pytest

from scholarrag.config import RerankConfig, RetrievalConfig
from scholarrag.models import Chunk, DocumentInfo
from scholarrag.retrieval.embedder import HashEmbedder
from scholarrag.retrieval.index import VectorIndex
from scholarrag.retrieval.retriever import Retriever
from scholarrag.storage.registry import Registry

pytestmark = pytest.mark.perf

N_CHUNKS = 10_000
N_DOCS = 100
N_QUERIES = 20
BUDGET_S = 0.300

_VOCAB = [f"term{i}" for i in range(2000)]


def _text(rng: random.Random) -> str:
    return " ".join(rng.choice(_VOCAB) for _ in range(60))


@pytest.fixture(scope="module")
def perf_parts(tmp_path_factory: pytest.TempPathFactory) -> tuple[Registry, VectorIndex]:
    root: Path = tmp_path_factory.mktemp("perf")
    rng = random.Random(1234)
    embedder = HashEmbedder()
    registry = Registry(root / "registry.db")
    index = VectorIndex(embedder.dim, embedder.name)
    per_doc = N_CHUNKS // N_DOCS
    for d in range(N_DOCS):
        chunks = [
            Chunk(
                id=f"d{d}-c{i}",
                doc_id=f"d{d}",
                page=i // 5 + 1,
                text=_text(rng),
                char_start=0,
                char_end=0,
            )
            for i in range(per_doc)
        ]
        doc = DocumentInfo(
            id=f"d{d}",
            title=f"Doc {d}",
            file_hash=f"hash{d}",
            path=f"doc{d}.pdf",
            num_chunks=len(chunks),
        )
        registry.add_document(doc, chunks)
        index.add([c.id for c in chunks], embedder.embed_documents([c.text for c in chunks]))
    assert len(index) == N_CHUNKS
    return registry, index


def _queries() -> list[str]:
    rng = random.Random(99)
    return [" ".join(rng.choice(_VOCAB) for _ in range(8)) for _ in range(N_QUERIES)]


def _measure(retriever: Retriever) -> list[float]:
    queries = _queries()
    retriever.retrieve(queries[0])  # warm-up: lazy BM25 build, caches
    times: list[float] = []
    for q in queries:
        start = time.perf_counter()
        results = retriever.retrieve(q)
        times.append(time.perf_counter() - start)
        assert len(results) == 5
    return times


def _report(label: str, times: list[float]) -> float:
    median = statistics.median(times)
    p95 = sorted(times)[int(0.95 * (len(times) - 1) + 0.5)]
    print(f"\n[perf] {label}: median={median * 1000:.1f} ms p95={p95 * 1000:.1f} ms")
    return median


@pytest.mark.parametrize("mode", ["dense", "hybrid"])
def test_retrieve_median_latency_under_300ms_at_10k_chunks(
    perf_parts: tuple[Registry, VectorIndex], mode: str
) -> None:
    registry, index = perf_parts
    retriever = Retriever(
        registry,
        index,
        HashEmbedder(),
        RetrievalConfig.model_validate({"mode": mode}),
        RerankConfig(enabled=False),
    )
    median = _report(mode, _measure(retriever))
    assert median < BUDGET_S
