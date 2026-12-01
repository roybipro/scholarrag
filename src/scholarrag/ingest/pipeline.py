"""Folder / file ingestion: extract, dedupe by hash, chunk, register (FR-1..3, FR-7, NFR-3)."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path

from scholarrag.config import ChunkingConfig
from scholarrag.ingest.chunking import chunk_document
from scholarrag.ingest.pdf import ExtractedPDF, extract_pdf, sha256_file
from scholarrag.ingest.text import TEXT_SUFFIXES, extract_text_file
from scholarrag.logs import get_logger
from scholarrag.models import Chunk, DocumentInfo
from scholarrag.storage.registry import Registry

log = get_logger("ingest")


@dataclass
class IngestReport:
    added: list[DocumentInfo] = field(default_factory=list)
    skipped_duplicates: list[str] = field(default_factory=list)
    no_text_layer: list[str] = field(default_factory=list)
    failed: dict[str, str] = field(default_factory=dict)
    new_chunks: list[Chunk] = field(default_factory=list)

    def summary(self) -> dict[str, int]:
        return {
            "added": len(self.added),
            "skipped_duplicates": len(self.skipped_duplicates),
            "no_text_layer": len(self.no_text_layer),
            "failed": len(self.failed),
            "new_chunks": len(self.new_chunks),
        }


def doc_id_for(file_hash: str) -> str:
    """Stable, content-derived ID so gold sets survive re-ingestion."""
    return f"d_{file_hash[:12]}"


SUPPORTED_SUFFIXES = (".pdf", *TEXT_SUFFIXES)


def is_supported(path: Path) -> bool:
    return path.suffix.lower() in SUPPORTED_SUFFIXES


def extract_document(path: Path) -> ExtractedPDF:
    """Extract any supported input: PDFs page by page, text formats as one page (FR-7)."""
    if path.suffix.lower() in TEXT_SUFFIXES:
        return extract_text_file(path)
    return extract_pdf(path)


def find_documents(folder: Path) -> list[Path]:
    return sorted(p for p in folder.rglob("*") if p.is_file() and is_supported(p))


class Ingestor:
    def __init__(self, registry: Registry, chunking: ChunkingConfig) -> None:
        self.registry = registry
        self.chunking = chunking

    def ingest_paths(self, paths: Iterable[Path], tags: list[str] | None = None) -> IngestReport:
        report = IngestReport()
        for path in paths:
            try:
                self._ingest_one(path, tags or [], report)
            except Exception as exc:  # bad files are logged and skipped, never fatal
                report.failed[str(path)] = f"{type(exc).__name__}: {exc}"
                log.warning("ingest_failed", extra={"path": str(path), "error": str(exc)})
        log.info("ingest_done", extra=report.summary())
        return report

    def ingest_folder(self, folder: Path, tags: list[str] | None = None) -> IngestReport:
        if not folder.is_dir():
            raise FileNotFoundError(f"not a folder: {folder}")
        return self.ingest_paths(find_documents(folder), tags)

    def _ingest_one(self, path: Path, tags: list[str], report: IngestReport) -> None:
        file_hash = sha256_file(path)
        if self.registry.has_hash(file_hash):
            report.skipped_duplicates.append(str(path))
            log.info("ingest_duplicate", extra={"path": str(path)})
            return
        extracted = extract_document(path)
        doc_id = doc_id_for(file_hash)
        has_text = extracted.has_text
        chunks = (
            chunk_document(doc_id, extracted.pages, self.chunking)
            if has_text
            else []
        )
        doc = DocumentInfo(
            id=doc_id,
            title=extracted.title,
            file_hash=file_hash,
            path=str(path),
            year=extracted.year,
            tags=tags,
            status="indexed" if has_text else "no_text_layer",
            num_pages=len(extracted.pages),
            num_chunks=len(chunks),
        )
        self.registry.add_document(doc, chunks)
        report.added.append(doc)
        report.new_chunks.extend(chunks)
        if not has_text:
            report.no_text_layer.append(str(path))
            log.warning("ingest_no_text_layer", extra={"path": str(path), "doc_id": doc_id})
        else:
            log.info(
                "ingest_document",
                extra={"path": str(path), "doc_id": doc_id, "pages": doc.num_pages,
                       "chunks": len(chunks)},
            )
