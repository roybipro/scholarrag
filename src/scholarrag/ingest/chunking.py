"""Character chunkers (FR-8). Chunks never cross page boundaries, so every chunk has one page."""

from __future__ import annotations

from collections.abc import Sequence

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


def chunk_pages(
    doc_id: str, pages: Sequence[str], size: int = 800, overlap: int = 150
) -> list[Chunk]:
    chunks: list[Chunk] = []
    for page_no, page_text in enumerate(pages, start=1):
        for i, (s, e) in enumerate(split_text(page_text, size, overlap)):
            chunks.append(
                Chunk(
                    id=f"{doc_id}:p{page_no}:c{i}",
                    doc_id=doc_id,
                    page=page_no,
                    text=page_text[s:e],
                    char_start=s,
                    char_end=e,
                )
            )
    return chunks
