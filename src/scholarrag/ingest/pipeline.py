"""Folder / file ingestion: extract, dedupe by hash, chunk, register, link BibTeX
(FR-1..3, FR-6, FR-7, NFR-3)."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path

from scholarrag.config import ChunkingConfig
from scholarrag.ingest.bibtex import (
    DocCandidate,
    find_doi,
    link_entries,
    normalize_doi,
    parse_bibtex_file,
)
from scholarrag.ingest.chunking import chunk_document
from scholarrag.ingest.ocr import (
    OcrEngine,
    OcrUnavailableError,
    ocr_text_usable,
    pages_needing_ocr,
)
from scholarrag.ingest.pdf import (
    ExtractedPDF,
    clean_text,
    extract_pdf,
    guess_title,
    sha256_file,
)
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
    bib_linked: dict[str, str] = field(default_factory=dict)  # doc_id -> BibTeX key
    bib_unmatched: list[str] = field(default_factory=list)  # BibTeX keys with no document
    ocr_used: list[str] = field(default_factory=list)  # paths with at least one OCR'd page

    def summary(self) -> dict[str, int]:
        return {
            "added": len(self.added),
            "skipped_duplicates": len(self.skipped_duplicates),
            "no_text_layer": len(self.no_text_layer),
            "failed": len(self.failed),
            "new_chunks": len(self.new_chunks),
            "bib_linked": len(self.bib_linked),
            "bib_unmatched": len(self.bib_unmatched),
            "ocr_used": len(self.ocr_used),
        }


def doc_id_for(file_hash: str) -> str:
    """Stable, content-derived ID so gold sets survive re-ingestion."""
    return f"d_{file_hash[:12]}"


SUPPORTED_SUFFIXES = (".pdf", *TEXT_SUFFIXES)


def is_supported(path: Path) -> bool:
    return path.suffix.lower() in SUPPORTED_SUFFIXES


def extract_document(path: Path, ocr: OcrEngine | None = None) -> ExtractedPDF:
    """Extract any supported input: PDFs page by page, text formats as one page (FR-7).

    With an OCR engine, PDF pages that have no text layer are OCR'd (FR-5). OCR problems
    never fail the document: it keeps whatever text it had, and a PDF with none is
    flagged `no_text_layer` by the caller.
    """
    if path.suffix.lower() in TEXT_SUFFIXES:
        return extract_text_file(path)
    extracted = extract_pdf(path)
    todo = pages_needing_ocr(extracted.pages) if ocr is not None else []
    if not todo:
        return extracted
    assert ocr is not None
    try:
        texts = ocr(path, todo)
    except OcrUnavailableError:
        raise
    except Exception as exc:  # a bad page render or Tesseract crash: keep the text layer
        log.warning("ocr_failed", extra={"path": str(path), "error": str(exc)})
        return extracted
    for i, raw in texts.items():
        text = clean_text(raw)
        if ocr_text_usable(text):
            extracted.pages[i] = text
            extracted.ocr_pages.append(i)
    extracted.ocr_pages.sort()
    if extracted.ocr_pages and extracted.title == path.stem and extracted.pages:
        # The title guess ran on an empty first page; retry on the OCR text.
        extracted.title = guess_title(None, extracted.pages[0], path.stem)
    return extracted


def find_documents(folder: Path) -> list[Path]:
    return sorted(p for p in folder.rglob("*") if p.is_file() and is_supported(p))


def find_bibtex(folder: Path) -> list[Path]:
    return sorted(p for p in folder.rglob("*") if p.is_file() and p.suffix.lower() == ".bib")


class Ingestor:
    def __init__(self, registry: Registry, chunking: ChunkingConfig,
                 ocr: OcrEngine | None = None) -> None:
        self.registry = registry
        self.chunking = chunking
        self.ocr = ocr

    def extract(self, path: Path) -> ExtractedPDF:
        """Extract one document, dropping OCR for the rest of the run if it is unavailable."""
        try:
            return extract_document(path, self.ocr)
        except OcrUnavailableError as exc:
            # Say it once, then carry on without OCR for the rest of this run.
            log.warning("ocr_unavailable", extra={"error": str(exc)})
            self.ocr = None
            return extract_document(path)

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
        report = self.ingest_paths(find_documents(folder), tags)
        bib_files = find_bibtex(folder)
        if bib_files:
            self.link_bibtex(bib_files, report)
        return report

    def link_bibtex(self, bib_files: Iterable[Path], report: IngestReport | None = None
                    ) -> IngestReport:
        """Link BibTeX entries to documents that have no entry yet (FR-6).

        A linked document takes the entry's title, year, authors, venue and DOI. Documents
        already linked keep their metadata, so manual edits made after linking survive a
        re-ingest. DOIs are looked up in each document's first-page text.
        """
        report = report or IngestReport()
        entries = []
        for path in bib_files:
            try:
                entries.extend(parse_bibtex_file(path))
            except OSError as exc:
                report.failed[str(path)] = f"{type(exc).__name__}: {exc}"
        docs = [d for d in self.registry.list_documents() if d.bibtex_key is None]
        candidates = [
            # DOIs typed by hand are stored as given; compare them in normalised form.
            DocCandidate(d.id, d.title, normalize_doi(d.doi) or self._first_page_doi(d.id))
            for d in docs
        ]
        result = link_entries(entries, candidates)
        doi_found = {c.doc_id: c.doi for c in candidates}
        for doc_id, e in result.links.items():
            self.registry.update_document(
                doc_id, title=e.title, year=e.year, authors=list(e.authors) or None,
                venue=e.venue, doi=e.doi or doi_found.get(doc_id), bibtex_key=e.key,
            )
            report.bib_linked[doc_id] = e.key
            log.info("bib_linked", extra={"doc_id": doc_id, "key": e.key,
                                          "how": result.how[doc_id]})
        linked_keys = set(report.bib_linked.values())
        already = {d.bibtex_key for d in self.registry.list_documents()} - {None}
        report.bib_unmatched.extend(
            e.key for e in result.unmatched if e.key not in linked_keys | already
        )
        return report

    def _first_page_doi(self, doc_id: str) -> str | None:
        text = " ".join(c.text for c in self.registry.chunks_for(doc_id) if c.page == 1)
        return find_doi(text)

    def _ingest_one(self, path: Path, tags: list[str], report: IngestReport) -> None:
        file_hash = sha256_file(path)
        if self.registry.has_hash(file_hash):
            report.skipped_duplicates.append(str(path))
            log.info("ingest_duplicate", extra={"path": str(path)})
            return
        extracted = self.extract(path)
        doc_id = doc_id_for(file_hash)
        has_text = extracted.has_text
        chunks = (
            chunk_document(doc_id, extracted.pages, self.chunking, extracted.ocr_pages)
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
        if extracted.ocr_pages:
            report.ocr_used.append(str(path))
            log.info("ingest_ocr", extra={"path": str(path), "doc_id": doc_id,
                                          "ocr_pages": [i + 1 for i in extracted.ocr_pages]})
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
