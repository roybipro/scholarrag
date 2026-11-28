"""Application container shared by the CLI and the API. Components are built lazily."""

from __future__ import annotations

import random
import threading
from collections.abc import Iterable
from pathlib import Path

import numpy as np

from scholarrag.config import Settings
from scholarrag.evaluation.runner import load_gold, run_eval
from scholarrag.generation.answerer import Answerer
from scholarrag.generation.faithfulness import LLMJudge
from scholarrag.generation.llm import LLM, build_llm
from scholarrag.ingest.pipeline import Ingestor, IngestReport
from scholarrag.logs import get_logger
from scholarrag.models import Chunk, Filters, QueryResponse
from scholarrag.retrieval.embedder import Embedder, build_embedder
from scholarrag.retrieval.index import VectorIndex
from scholarrag.retrieval.retriever import Retriever
from scholarrag.storage.registry import Registry

log = get_logger("service")


class ScholarRAG:
    def __init__(
        self,
        settings: Settings,
        *,
        embedder: Embedder | None = None,
        llm: LLM | None = None,
        judge_llm: LLM | None = None,
    ) -> None:
        self.settings = settings
        random.seed(settings.seed)
        np.random.seed(settings.seed)
        self.registry = Registry(settings.paths.db_path)
        self._embedder = embedder
        self._llm = llm
        self._judge_llm = judge_llm
        self._index: VectorIndex | None = None
        self._retriever: Retriever | None = None
        self._lock = threading.RLock()

    # lazy components -------------------------------------------------------
    @property
    def embedder(self) -> Embedder:
        if self._embedder is None:
            self._embedder = build_embedder(self.settings.embedding)
        return self._embedder

    @property
    def llm(self) -> LLM:
        if self._llm is None:
            self._llm = build_llm(self.settings.llm)
        return self._llm

    @property
    def judge_llm(self) -> LLM:
        """The faithfulness judge; the generator LLM unless `faithfulness.provider/model` is set."""
        if self._judge_llm is None:
            f = self.settings.faithfulness
            if f.provider is None and f.model is None:
                self._judge_llm = self.llm
            else:
                self._judge_llm = build_llm(f.judge_llm_config(self.settings.llm))
        return self._judge_llm

    @property
    def index(self) -> VectorIndex:
        if self._index is None:
            cfg = self.settings
            loaded = VectorIndex.load(cfg.paths.index_dir, cfg.index.name, self.embedder.name)
            if loaded is None:
                loaded = VectorIndex(self.embedder.dim, self.embedder.name)
                if self.registry.all_chunks():
                    self._index = loaded
                    self.rebuild_index()
                    return self._index
            self._index = loaded
        return self._index

    @property
    def retriever(self) -> Retriever:
        if self._retriever is None:
            self._retriever = Retriever(
                self.registry,
                self.index,
                self.embedder,
                self.settings.retrieval,
                self.settings.rerank,
            )
        return self._retriever

    def answerer(self) -> Answerer:
        return Answerer(self.settings, self.retriever, self.llm, LLMJudge(self.judge_llm))

    # operations ------------------------------------------------------------
    def _save_index(self) -> None:
        assert self._index is not None
        self._index.save(self.settings.paths.index_dir, self.settings.index.name)
        if self._retriever is not None:
            self._retriever.index = self._index
            self._retriever.invalidate()

    def _embed_chunks(self, chunks: list[Chunk]) -> None:
        if not chunks:
            return
        vecs = self.embedder.embed_documents([c.text for c in chunks])
        self.index.add([c.id for c in chunks], vecs)

    def ingest(self, folder: Path | None = None, *, paths: Iterable[Path] | None = None,
               tags: list[str] | None = None) -> IngestReport:
        ingestor = Ingestor(self.registry, self.settings.chunking)
        with self._lock:
            _ = self.index  # load (or migrate) before adding
            if folder is not None:
                report = ingestor.ingest_folder(folder, tags)
            else:
                report = ingestor.ingest_paths(paths or [], tags)
            self._embed_chunks(report.new_chunks)
            self._save_index()
        return report

    def rebuild_index(self) -> int:
        """Re-embed every chunk with the current embedding model (FR-12)."""
        with self._lock:
            chunks = self.registry.all_chunks()
            self._index = VectorIndex(self.embedder.dim, self.embedder.name)
            self._embed_chunks(chunks)
            self._save_index()
            log.info("index_rebuilt", extra={"chunks": len(chunks), "model": self.embedder.name})
            return len(chunks)

    def delete_document(self, doc_id: str) -> bool:
        with self._lock:
            if self.registry.get_document(doc_id) is None:
                return False
            removed = self.registry.delete_document(doc_id)
            self.index.remove(removed)
            self._save_index()
            return True

    def ask(self, question: str, top_k: int | None = None, filters: Filters | None = None,
            check: bool | None = None) -> QueryResponse:
        return self.answerer().ask(question, top_k=top_k, filters=filters, check=check)

    def evaluate(self, gold_path: Path, *, generate: bool = False,
                 run_name: str | None = None) -> tuple[Path, dict[str, object]]:
        gold = load_gold(gold_path)
        answerer = self.answerer() if generate else None
        return run_eval(self.settings, self.retriever, gold, answerer, run_name)
