"""Character chunkers (FR-8, FR-9). Chunks never cross page boundaries, so every chunk has
one page. The section-aware strategy also never lets a chunk span a section heading."""

from __future__ import annotations

import itertools
from collections.abc import Collection, Sequence

from scholarrag.config import ChunkingConfig
from scholarrag.ingest.sections import Heading, detect_headings, section_at, section_matches
from scholarrag.models import Chunk


def _snap_end(text: str, start: int, end: int, size: int) -> int:
    """Move `end` back to the last whitespace, if one exists in the final 40% of the window."""
    if end >= len(text):
        return len(text)
    floor = start + int(size * 0.6)
    cut = max(text.rfind(" ", floor, end), text.rfind("\n", floor, end))
    return cut if cut > start else end


def _snap_start(text: str, start: int, limit: int) -> int:
    """Move `start` forward to the next word boundary, without passing `limit`."""
    if start == 0 or text[start - 1].isspace():
        return start
    for i in range(start, min(limit, len(text))):
        if text[i].isspace():
            return i + 1
    return start


def split_text(text: str, size: int, overlap: int) -> list[tuple[int, int]]:
    """Return (start, end) character spans covering `text` with the given overlap."""
    if overlap >= size:
        raise ValueError("chunk overlap must be smaller than chunk size")
    spans: list[tuple[int, int]] = []
    n = len(text)
    start = 0
    while start < n:
        end = _snap_end(text, start, min(start + size, n), size)
        s, e = start, end
        while s < e and text[s].isspace():
            s += 1
        while e > s and text[e - 1].isspace():
            e -= 1
        if e > s:
            spans.append((s, e))
        if end >= n:
            break
        nxt = _snap_start(text, max(end - overlap, start + 1), end)
        start = nxt if nxt > start else end
    return spans


def _segments(
    page_no: int, text: str, headings: Sequence[Heading], min_chars: int
) -> list[tuple[int, int, int]]:
    """Split one page at the headings on it, as (start, end, label_offset).

    Tiny pieces (a title block, a heading at the foot of the page) join the following piece,
    or the previous one at the end of the page, so they never become chunks of their own.
    `label_offset` is where the piece that names the merged segment begins.
    """
    cuts = sorted({h.offset for h in headings if h.page == page_no and 0 < h.offset < len(text)})
    bounds = [0, *cuts, len(text)]
    segs = [(a, b) for a, b in itertools.pairwise(bounds) if text[a:b].strip()]
    merged: list[tuple[int, int, int]] = []
    carry: int | None = None  # start of tiny pieces waiting to join the next one
    for a, b in segs:
        start = a if carry is None else carry
        if len(text[start:b].strip()) < min_chars:
            carry = start
            continue
        merged.append((start, b, a))
        carry = None
    if carry is not None:
        if merged:
            first, _, label = merged[-1]
            merged[-1] = (first, len(text), label)
        else:
            merged.append((carry, len(text), carry))
    return merged


def chunk_pages(
    doc_id: str,
    pages: Sequence[str],
    size: int = 800,
    overlap: int = 150,
    *,
    strategy: str = "fixed",
    detect_sections: bool = True,
    min_section_chars: int = 200,
    exclude_sections: Sequence[str] = (),
    ocr_pages: Collection[int] = (),
) -> list[Chunk]:
    """Chunk `pages`; chunks on a page listed in `ocr_pages` (0-based) are marked `ocr`."""
    ocr_set = set(ocr_pages)
    headings = detect_headings(pages) if (detect_sections or strategy == "section") else []
    chunks: list[Chunk] = []
    for page_no, page_text in enumerate(pages, start=1):
        if strategy == "section":
            segments = _segments(page_no, page_text, headings, min_section_chars)
        else:
            segments = [(0, len(page_text), 0)]
        i = 0
        for seg_start, seg_end, label_at in segments:
            seg = page_text[seg_start:seg_end]
            for s, e in split_text(seg, size, overlap):
                start, end = seg_start + s, seg_start + e
                # Label by where the chunk starts (so a chunk opening with a heading belongs
                # to it), skipping past a tiny merged piece at the front of the segment.
                where = max(start, label_at)
                section = section_at(headings, page_no, where) if headings else None
                if section is not None and exclude_sections and section_matches(
                    section, exclude_sections
                ):
                    continue
                chunks.append(
                    Chunk(
                        id=f"{doc_id}:p{page_no}:c{i}",
                        doc_id=doc_id,
                        page=page_no,
                        section=section,
                        text=page_text[start:end],
                        char_start=start,
                        char_end=end,
                        ocr=(page_no - 1) in ocr_set,
                    )
                )
                i += 1
    return chunks


def chunk_document(
    doc_id: str,
    pages: Sequence[str],
    cfg: ChunkingConfig,
    ocr_pages: Collection[int] = (),
) -> list[Chunk]:
    return chunk_pages(
        doc_id,
        pages,
        cfg.size,
        cfg.overlap,
        strategy=cfg.strategy,
        detect_sections=cfg.detect_sections,
        min_section_chars=cfg.min_section_chars,
        exclude_sections=cfg.exclude_sections,
        ocr_pages=ocr_pages,
    )
