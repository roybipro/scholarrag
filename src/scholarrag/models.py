"""Shared data types passed between ingestion, retrieval, generation, API and evaluation."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

DocStatus = Literal["indexed", "no_text_layer", "failed"]
ClaimLabel = Literal["supported", "partially_supported", "unsupported", "no_citation"]


class DocumentInfo(BaseModel):
    id: str
    title: str
    file_hash: str
    path: str
    year: int | None = None
    tags: list[str] = Field(default_factory=list)
    status: DocStatus = "indexed"
    num_pages: int = 0
    num_chunks: int = 0
    # Bibliographic metadata, filled from a linked BibTeX entry (FR-6).
    authors: list[str] = Field(default_factory=list)
    venue: str | None = None
    doi: str | None = None
    bibtex_key: str | None = None


class Chunk(BaseModel):
    id: str
    doc_id: str
    page: int
    section: str | None = None
    text: str
    char_start: int
    char_end: int
    ocr: bool = False  # text came from OCR of a scanned page, not the PDF text layer (FR-5)


class RetrievedChunk(BaseModel):
    chunk_id: str
    doc_id: str
    title: str
    page: int
    section: str | None = None
    text: str
    score: float
    rank: int
    dense_score: float | None = None
    ocr: bool = False


class Filters(BaseModel):
    doc_ids: list[str] | None = None
    years: list[int] | None = None
    tags: list[str] | None = None
    # Canonical section names ("method", "results", ...) or heading titles (FR-4).
    sections: list[str] | None = None

    def is_empty(self) -> bool:
        return not (self.doc_ids or self.years or self.tags or self.sections)


class Citation(BaseModel):
    index: int
    doc_id: str
    title: str
    page: int
    chunk_id: str
    quote: str
    ocr: bool = False  # the quoted page was OCR'd, so the quote may contain recognition errors


class Claim(BaseModel):
    text: str
    citations: list[int] = Field(default_factory=list)
    label: ClaimLabel | None = None
    rationale: str | None = None


class QueryResponse(BaseModel):
    question: str
    answer: str
    refused: bool = False
    citations: list[Citation] = Field(default_factory=list)
    invalid_citations: list[int] = Field(default_factory=list)
    claims: list[Claim] = Field(default_factory=list)
    faithfulness: float | None = None
    retrieved_chunks: list[RetrievedChunk] = Field(default_factory=list)
    latency_ms: dict[str, float] = Field(default_factory=dict)


class PaperComparison(BaseModel):
    """One paper's answer on the compared dimension (retrieval restricted to that paper)."""

    doc_id: str
    title: str
    response: QueryResponse


class PaperSummary(BaseModel):
    """One paper's cited summary. `response.retrieved_chunks` holds the passages it read."""

    doc_id: str
    title: str
    passages_read: int
    passages_total: int
    response: QueryResponse


class SummaryResponse(BaseModel):
    """`POST /summarize`: one summary per paper, each citing only its own paper."""

    papers: list[PaperSummary] = Field(default_factory=list)


class CompareResponse(BaseModel):
    """`POST /compare`: the same question asked of each paper separately."""

    dimension: str
    question: str
    papers: list[PaperComparison] = Field(default_factory=list)
