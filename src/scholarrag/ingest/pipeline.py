"""Folder / file ingestion: extract, dedupe by hash, chunk, register (FR-1..3, NFR-3)."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path

from scholarrag.config import ChunkingConfig
from scholarrag.ingest.chunking import chunk_pages
from scholarrag.ingest.pdf import extract_pdf, sha256_file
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


def find_pdfs(folder: Path) -> list[Path]:
    return sorted(p for p in folder.rglob("*") if p.is_file() and p.suffix.lower() == ".pdf")


class Ingestor:
    def __init__(self, registry: Registry, chunking: ChunkingConfig) -> None:
        self.registry = registry
        self.chunking = chunking

    def ingest_paths(self, paths: Iterable[Path], tags: list[str] | None = None) -> IngestReport:
        report = IngestReport()
        for path in paths:
            try:
                self._ingest_one(path, tags or [], report)
            except Exception as exc:  # bad PDFs are logged and skipped, never fatal
                report.failed[str(path)] = f"{type(exc).__name__}: {exc}"
                log.warning("ingest_failed", extra={"path": str(path), "error": str(exc)})
        log.info("ingest_done", extra=report.summary())
        return report

    def ingest_folder(self, folder: Path, tags: list[str] | None = None) -> IngestReport:
        if not folder.is_dir():
            raise FileNotFoundError(f"not a folder: {folder}")
        return self.ingest_paths(find_pdfs(folder), tags)

    def _ingest_one(self, path: Path, tags: list[str], report: IngestReport) -> None:
        file_hash = sha256_file(path)
        if self.registry.has_hash(file_hash):
            report.skipped_duplicates.append(str(path))
            log.info("ingest_duplicate", extra={"path": str(path)})
            return
        extracted = extract_pdf(path)
        doc_id = doc_id_for(file_hash)
        has_text = extracted.has_text
        chunks = (
            chunk_pages(doc_id, extracted.pages, self.chunking.size, self.chunking.overlap)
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
