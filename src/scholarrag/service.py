"""Application container shared by the CLI and the API. Components are built lazily."""

from __future__ import annotations

import random
import threading
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from scholarrag.config import Settings, with_overrides
from scholarrag.evaluation.runner import load_gold, run_eval
from scholarrag.generation.answerer import Answerer, StreamEvent
from scholarrag.generation.faithfulness import FaithfulnessChecker, LLMJudge, NLIJudge
from scholarrag.generation.llm import LLM, build_llm
from scholarrag.generation.summary import DEFAULT_PASSAGES, as_retrieved, select_passages
from scholarrag.ingest.chunking import chunk_document
from scholarrag.ingest.ocr import OcrEngine, OcrUnavailableError, TesseractOcr
from scholarrag.ingest.pdf import sha256_file
from scholarrag.ingest.pipeline import Ingestor, IngestReport, extract_document
from scholarrag.logs import get_logger
from scholarrag.models import (
    Chunk,
    CompareResponse,
    DocumentInfo,
    Filters,
    PaperComparison,
    PaperSummary,
    QueryResponse,
    SummaryResponse,
)
from scholarrag.retrieval.embedder import Embedder, build_embedder
from scholarrag.retrieval.index import VectorIndex
from scholarrag.retrieval.retriever import Retriever
from scholarrag.storage.registry import Registry

log = get_logger("service")


@dataclass
class OcrRetryReport:
    """Outcome of `retry_ocr`: papers flagged no_text_layer, OCR'd after the fact (FR-5)."""

    fixed: list[str] = field(default_factory=list)  # doc IDs now indexed
    still_empty: list[str] = field(default_factory=list)  # OCR found no usable text
    missing: list[str] = field(default_factory=list)  # source file moved or changed
    chunks: int = 0


@dataclass
class RechunkReport:
    documents: int = 0
    chunks: int = 0
    missing: list[str] = field(default_factory=list)  # source file moved or changed


# Asked of each paper in `compare`; the answerer's prompt still requires citations.
COMPARE_QUESTION = "What does this paper report about {dimension}?"


class NoTextError(ValueError):
    """A paper has no searchable text (e.g. a scan added without OCR)."""


class ScholarRAG:
    def __init__(
        self,
        settings: Settings,
        *,
        embedder: Embedder | None = None,
        llm: LLM | None = None,
        judge_llm: LLM | None = None,
        checker: FaithfulnessChecker | None = None,
        ocr: OcrEngine | None = None,
    ) -> None:
        self.settings = settings
        if ocr is None and settings.ocr.enabled:
            ocr = TesseractOcr(settings.ocr.language, settings.ocr.dpi,
                               max_pages=settings.ocr.max_pages,
                               timeout_s=settings.ocr.timeout_s)
        self.ocr = ocr
        random.seed(settings.seed)
        np.random.seed(settings.seed)
        self.registry = Registry(settings.paths.db_path)
        self._embedder = embedder
        self._llm = llm
        self._judge_llm = judge_llm
        self._checker = checker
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

    @property
    def checker(self) -> FaithfulnessChecker:
        """The faithfulness checker picked by `faithfulness.checker` (LLM judge or NLI)."""
        if self._checker is None:
            f = self.settings.faithfulness
            if f.checker == "nli":
                self._checker = NLIJudge(f.nli_model, supported=f.nli_supported,
                                         partial=f.nli_partial)
            else:
                self._checker = LLMJudge(self.judge_llm)
        return self._checker

    def answerer(self) -> Answerer:
        return Answerer(self.settings, self.retriever, self.llm, self.checker)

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
        ingestor = Ingestor(self.registry, self.settings.chunking, self.ocr)
        with self._lock:
            _ = self.index  # load (or migrate) before adding
            if folder is not None:
                report = ingestor.ingest_folder(folder, tags)
            else:
                report = ingestor.ingest_paths(paths or [], tags)
            self._note_chunking(bool(report.new_chunks))
            self._embed_chunks(report.new_chunks)
            self._save_index()
        return report

    def link_bibtex(self, bib_files: Iterable[Path]) -> IngestReport:
        """Link BibTeX entries to already-ingested papers (FR-6). Metadata only: the index is
        unchanged because retrieval reads titles from the registry."""
        with self._lock:
            return Ingestor(self.registry, self.settings.chunking).link_bibtex(bib_files)

    def _note_chunking(self, adding: bool) -> None:
        """Track which chunking config produced the indexed chunks."""
        index = self.index
        current = self.settings.chunking.model_dump()
        if index.chunking is None and len(index) == 0:
            index.chunking = current
        elif adding and index.chunking is not None and index.chunking != current:
            index.mixed_chunking = True
            log.warning("chunking_mixed", extra={"indexed": index.chunking, "config": current,
                                                 "fix": "scholarrag index --rechunk"})

    def eval_settings(self) -> Settings:
        """Settings as actually evaluated: chunking comes from the index, not the config,
        so a run's config.yaml records how its chunks were really made."""
        chunking = self.index.chunking
        if self.index.mixed_chunking:
            log.warning("eval_on_mixed_chunking", extra={"fix": "scholarrag index --rechunk"})
        if chunking and chunking != self.settings.chunking.model_dump():
            return with_overrides(self.settings, {"chunking": chunking})
        return self.settings

    def rebuild_index(self) -> int:
        """Re-embed every chunk with the current embedding model (FR-12)."""
        with self._lock:
            chunks = self.registry.all_chunks()
            old = self._index
            self._index = VectorIndex(self.embedder.dim, self.embedder.name)
            if old is not None:  # re-embedding keeps the chunks, so keep their provenance
                self._index.chunking, self._index.mixed_chunking = (
                    old.chunking, old.mixed_chunking)
            self._embed_chunks(chunks)
            self._save_index()
            log.info("index_rebuilt", extra={"chunks": len(chunks), "model": self.embedder.name})
            return len(chunks)

    def retry_ocr(self) -> OcrRetryReport:
        """OCR papers that were added as `no_text_layer` before OCR was on (FR-5).

        Re-ingesting them is skipped as a duplicate and `rechunk` only touches indexed papers,
        so this is the way to make an existing scanned paper searchable. Document IDs stay
        the same. Raises OcrUnavailableError when OCR is off or not installed.
        """
        if self.ocr is None:
            raise OcrUnavailableError("OCR is off: set ocr.enabled: true in the config")
        report = OcrRetryReport()
        with self._lock:
            _ = self.index
            added: list[Chunk] = []
            for doc in self.registry.list_documents():
                if doc.status != "no_text_layer":
                    continue
                path = Path(doc.path)
                if not path.exists() or sha256_file(path) != doc.file_hash:
                    report.missing.append(doc.path)
                    continue
                extracted = extract_document(path, self.ocr)  # raises if OCR is unavailable
                chunks = (chunk_document(doc.id, extracted.pages, self.settings.chunking,
                                         extracted.ocr_pages)
                          if extracted.has_text else [])
                if not chunks:
                    report.still_empty.append(doc.id)
                    continue
                self.registry.replace_chunks(doc.id, chunks)
                # Keep a title the user set; replace only the file-name fallback.
                title = extracted.title if doc.title == path.stem else None
                self.registry.update_document(doc.id, status="indexed", title=title)
                added.extend(chunks)
                report.fixed.append(doc.id)
                log.info("ocr_retry_fixed", extra={"doc_id": doc.id, "chunks": len(chunks)})
            report.chunks = len(added)
            if added:
                self._note_chunking(True)
                self._embed_chunks(added)
                self._save_index()
        return report

    def rechunk(self) -> RechunkReport:
        """Re-extract and re-chunk every document with the current chunking config, keeping
        document IDs (so gold sets still apply), then rebuild the index (FR-12)."""
        report = RechunkReport()
        ingestor = Ingestor(self.registry, self.settings.chunking, self.ocr)
        with self._lock:
            for doc in self.registry.list_documents():
                if doc.status != "indexed":
                    continue
                path = Path(doc.path)
                if not path.exists() or sha256_file(path) != doc.file_hash:
                    report.missing.append(doc.path)
                    log.warning("rechunk_missing_file", extra={"doc_id": doc.id,
                                                               "path": doc.path})
                    continue
                extracted = ingestor.extract(path)
                chunks = chunk_document(doc.id, extracted.pages, self.settings.chunking,
                                        extracted.ocr_pages)
                if not chunks:
                    # E.g. an OCR'd scan with OCR now off: keep its old chunks, don't wipe them.
                    report.missing.append(doc.path)
                    log.warning("rechunk_no_text", extra={"doc_id": doc.id, "path": doc.path})
                    continue
                self.registry.replace_chunks(doc.id, chunks)
                report.documents += 1
                report.chunks += len(chunks)
            self.rebuild_index()
            assert self._index is not None
            self._index.chunking = self.settings.chunking.model_dump()
            self._index.mixed_chunking = bool(report.missing)
            self._save_index()
        log.info("rechunk_done", extra={"documents": report.documents, "chunks": report.chunks,
                                        "strategy": self.settings.chunking.strategy})
        return report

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

    def _documents(self, doc_ids: Iterable[str]) -> list[DocumentInfo]:
        """The documents, de-duplicated, in order. Raises KeyError for an unknown ID."""
        docs = []
        for doc_id in dict.fromkeys(doc_ids):
            doc = self.registry.get_document(doc_id)
            if doc is None:
                raise KeyError(doc_id)
            docs.append(doc)
        return docs

    def summarize(self, doc_ids: list[str], passages: int = DEFAULT_PASSAGES,
                  check: bool | None = None) -> SummaryResponse:
        """Summarize each paper on its own, from up to `passages` passages spread over its
        sections (US-7). Raises KeyError for an unknown doc_id and NoTextError for a paper
        without text, both before any LLM call."""
        work = []
        for doc in self._documents(doc_ids):
            chunks = self.registry.chunks_for(doc.id)
            if not chunks:
                raise NoTextError(f"{doc.id} ({doc.title}) has no searchable text; "
                                  "if it is a scan, turn on OCR and run `scholarrag ocr`")
            work.append((doc, chunks))
        # No search, so no need to load the index and embedding model.
        answerer = Answerer(self.settings, None, self.llm, self.checker)
        papers = []
        for doc, chunks in work:
            picked = as_retrieved(select_passages(chunks, passages), doc.title)
            papers.append(PaperSummary(
                doc_id=doc.id, title=doc.title,
                passages_read=len(picked), passages_total=len(chunks),
                response=answerer.summarize(doc.title, picked, check=check),
            ))
        return SummaryResponse(papers=papers)

    def compare(self, doc_ids: list[str], dimension: str, top_k: int | None = None,
                check: bool | None = None) -> CompareResponse:
        """Compare papers on one dimension (e.g. "dataset", "evaluation metric").

        Asks the same question once per paper with retrieval limited to that paper, so every
        answer cites only its own paper. Raises KeyError for an unknown doc_id.
        """
        docs = self._documents(doc_ids)
        question = COMPARE_QUESTION.format(dimension=dimension.strip())
        answerer = self.answerer()
        papers = [
            PaperComparison(
                doc_id=doc.id,
                title=doc.title,
                response=answerer.ask(question, top_k=top_k,
                                      filters=Filters(doc_ids=[doc.id]), check=check),
            )
            for doc in docs
        ]
        return CompareResponse(dimension=dimension.strip(), question=question, papers=papers)

    def ask_stream(self, question: str, top_k: int | None = None,
                   filters: Filters | None = None,
                   check: bool | None = None) -> Iterator[StreamEvent]:
        return self.answerer().ask_stream(question, top_k=top_k, filters=filters, check=check)

    def evaluate(self, gold_path: Path, *, generate: bool = False,
                 run_name: str | None = None) -> tuple[Path, dict[str, object]]:
        gold = load_gold(gold_path)
        answerer = self.answerer() if generate else None
        return run_eval(self.eval_settings(), self.retriever, gold, answerer, run_name)

    def sweep(
        self,
        gold_path: Path,
        variants: list[tuple[str, dict[str, Any]]],
        *,
        generate: bool = False,
        run_name: str | None = None,
    ) -> list[tuple[str, Path, dict[str, object]]]:
        """Evaluate several retrieval/LLM variants on the same index; one run per variant."""
        gold = load_gold(gold_path)
        out: list[tuple[str, Path, dict[str, object]]] = []
        for name, overrides in variants:
            settings = with_overrides(self.eval_settings(), overrides)
            same_llm = "llm" not in overrides
            same_judge = same_llm and "faithfulness" not in overrides
            # An NLI checker does not depend on the LLM, so it survives an `llm` override.
            same_checker = "faithfulness" not in overrides and (
                same_llm or settings.faithfulness.checker == "nli")
            child = ScholarRAG(
                settings,
                embedder=self.embedder,
                llm=self._llm if same_llm else None,
                judge_llm=self._judge_llm if same_judge else None,
                # Load a shared NLI model once here rather than once per variant.
                checker=(self.checker if same_checker and (
                    self._checker is not None or settings.faithfulness.checker == "nli")
                    else None),
            )
            child._index = self.index  # share the loaded index
            answerer = child.answerer() if generate else None
            label = f"{run_name}-{name}" if run_name else f"sweep-{name}"
            run_dir, metrics = run_eval(settings, child.retriever, gold, answerer, label)
            if same_llm and child._llm is not None:
                self._llm = child._llm  # reuse a lazily built client for later variants
            out.append((name, run_dir, metrics))
        return out
