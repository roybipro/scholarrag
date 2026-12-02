"""Citation marker parsing and claim splitting (FR-19, FR-20)."""

from __future__ import annotations

import re
from collections.abc import Sequence

from scholarrag.generation.prompt import REFUSAL
from scholarrag.models import Citation, Claim, RetrievedChunk

MARKER = re.compile(r"\[(\d+(?:\s*[,;]\s*\d+)*)\]")
_SENT_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Z\[(\"'])")
_ONLY_MARKERS = re.compile(r"^(\s*\[\d+(?:\s*[,;]\s*\d+)*\]\s*)+[.!?]?\s*$")
_TOKEN = re.compile(r"[a-z0-9]+")


def is_refusal(answer: str) -> bool:
    norm = answer.strip().lower()
    return REFUSAL.lower().rstrip(".") in norm and len(norm) < len(REFUSAL) + 80


def markers_in(text: str) -> list[int]:
    out: list[int] = []
    for m in MARKER.finditer(text):
        for n in re.split(r"[,;]", m.group(1)):
            v = int(n.strip())
            if v not in out:
                out.append(v)
    return out


def strip_markers(text: str) -> str:
    text = MARKER.sub("", text)
    text = re.sub(r"\s+([.,;:!?])", r"\1", text)
    return re.sub(r"\s{2,}", " ", text).strip()


def split_claims(answer: str) -> list[Claim]:
    """One claim per sentence. A sentence made only of markers attaches to the previous one."""
    sentences: list[str] = []
    for para in answer.split("\n"):
        para = para.strip().lstrip("-*• ").strip()
        if not para:
            continue
        for sent in _SENT_SPLIT.split(para):
            if sentences and _ONLY_MARKERS.match(sent):
                sentences[-1] = f"{sentences[-1]} {sent.strip()}"
            elif sent.strip():
                sentences.append(sent.strip())
    claims = []
    for sent in sentences:
        text = strip_markers(sent)
        if len(_TOKEN.findall(text.lower())) < 3:  # headings, fragments
            continue
        claims.append(Claim(text=text, citations=markers_in(sent)))
    return claims


def _best_quote(chunk_text: str, claim_texts: Sequence[str], max_len: int = 300) -> str:
    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", chunk_text) if s.strip()]
    if not sentences:
        return chunk_text[:max_len]
    target = set(_TOKEN.findall(" ".join(claim_texts).lower()))
    best = max(sentences, key=lambda s: len(target & set(_TOKEN.findall(s.lower()))))
    return best if len(best) <= max_len else best[: max_len - 1] + "…"


def resolve_citations(
    claims: Sequence[Claim], answer: str, chunks: Sequence[RetrievedChunk]
) -> tuple[list[Citation], list[int]]:
    """Map [n] markers to retrieved chunks. Returns (valid citations, invalid marker numbers)."""
    used = markers_in(answer)
    valid = [n for n in used if 1 <= n <= len(chunks)]
    invalid = [n for n in used if n not in valid]
    citations = []
    for n in sorted(valid):
        chunk = chunks[n - 1]
        claim_texts = [c.text for c in claims if n in c.citations]
        citations.append(
            Citation(
                index=n,
                doc_id=chunk.doc_id,
                title=chunk.title,
                page=chunk.page,
                chunk_id=chunk.chunk_id,
                quote=_best_quote(chunk.text, claim_texts),
                ocr=chunk.ocr,
            )
        )
    return citations, invalid
