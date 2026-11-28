"""PDF text extraction per page (FR-2) and file hashing (FR-3)."""

from __future__ import annotations

import hashlib
import logging
import re
from dataclasses import dataclass
from pathlib import Path

from pypdf import PdfReader

# pypdf logs a warning per unparsed font; those are noise for text extraction.
logging.getLogger("pypdf").setLevel(logging.ERROR)

_WS = re.compile(r"[ \t\r\f\v]+")
_MIN_TEXT_CHARS = 50  # below this across the whole file, treat as no text layer


@dataclass
class ExtractedPDF:
    title: str
    pages: list[str]  # index 0 = page 1
    year: int | None  # heuristic (PDF creation date); user-editable later

    @property
    def has_text(self) -> bool:
        return sum(len(p.strip()) for p in self.pages) >= _MIN_TEXT_CHARS


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def clean_text(text: str) -> str:
    # Re-join words hyphenated across line breaks, collapse runs of spaces.
    text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)
    text = _WS.sub(" ", text)
    text = re.sub(r" *\n *", "\n", text)
    return re.sub(r"\n{3,}", "\n\n", text).strip()


def _guess_title(meta_title: str | None, first_page: str, fallback: str) -> str:
    if meta_title and len(meta_title.strip()) > 3 and not meta_title.lower().startswith(
        ("microsoft word", "untitled")
    ):
        return meta_title.strip()
    for line in first_page.splitlines():
        line = line.strip()
        if 10 <= len(line) <= 200 and not line.lower().startswith(("arxiv", "http")):
            return line
    return fallback


def _guess_year(raw_date: str | None) -> int | None:
    # PDF dates look like "D:20230415120000Z".
    if raw_date:
        m = re.search(r"(19|20)\d{2}", raw_date)
        if m:
            return int(m.group(0))
    return None


def extract_pdf(path: Path) -> ExtractedPDF:
    reader = PdfReader(str(path))
    pages = [clean_text(page.extract_text() or "") for page in reader.pages]
    meta = reader.metadata
    meta_title = meta.title if meta else None
    raw_date = None
    if meta:
        raw = meta.get("/CreationDate")
        raw_date = str(raw) if raw else None
    title = _guess_title(meta_title, pages[0] if pages else "", path.stem)
    return ExtractedPDF(title=title, pages=pages, year=_guess_year(raw_date))
