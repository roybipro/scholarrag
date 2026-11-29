"""OCR for scanned PDFs (FR-5), as an optional dependency.

Install with `pip install -e ".[ocr]"` plus the Tesseract binary (`brew install tesseract`,
`apt install tesseract-ocr`). Only pages without a text layer are OCR'd. When OCR is off or
unavailable, such PDFs are kept and flagged `no_text_layer`, as before.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any, Protocol

from scholarrag.logs import get_logger

log = get_logger("ocr")

# A page with fewer non-space characters than this is treated as having no text layer.
MIN_PAGE_CHARS = 20
# Longest rendered side in pixels: a huge /MediaBox at 200+ dpi would otherwise need GBs.
MAX_RENDER_PX = 8000


class OcrUnavailableError(RuntimeError):
    """OCR is enabled but its Python packages or the Tesseract binary are missing."""


class OcrEngine(Protocol):
    def __call__(self, path: Path, pages: Sequence[int]) -> dict[int, str]:
        """Return OCR text for the given 0-based page indices of the PDF at `path`."""
        ...


def ocr_text_usable(text: str) -> bool:
    """Reject OCR noise from figure-only or blank pages: too short, or mostly non-letters."""
    chars = "".join(text.split())
    if len(chars) < MIN_PAGE_CHARS:
        return False
    return sum(c.isalpha() for c in chars) / len(chars) >= 0.5


def pages_needing_ocr(pages: Sequence[str]) -> list[int]:
    return [i for i, p in enumerate(pages) if len("".join(p.split())) < MIN_PAGE_CHARS]


class TesseractOcr:
    """Render pages with pypdfium2 and read them with Tesseract (via pytesseract)."""

    def __init__(self, language: str = "eng", dpi: int = 200, *, max_pages: int = 200,
                 timeout_s: float = 60.0) -> None:
        self.language = language
        self.dpi = dpi
        self.max_pages = max_pages  # per document; the rest stay without text
        self.timeout_s = timeout_s  # per page, passed to Tesseract
        self._pdfium: Any = None
        self._tesseract: Any = None

    def _load(self) -> None:
        if self._tesseract is not None:
            return
        try:
            import pypdfium2
            import pytesseract
        except ImportError as exc:
            raise OcrUnavailableError(
                f"OCR needs the 'ocr' extra: pip install -e \".[ocr]\" ({exc.name} missing)"
            ) from exc
        try:
            pytesseract.get_tesseract_version()
        except pytesseract.TesseractNotFoundError as exc:
            raise OcrUnavailableError(
                "OCR needs the Tesseract binary on PATH (brew install tesseract / "
                "apt install tesseract-ocr)"
            ) from exc
        self._pdfium, self._tesseract = pypdfium2, pytesseract

    def __call__(self, path: Path, pages: Sequence[int]) -> dict[int, str]:
        self._load()
        if len(pages) > self.max_pages:
            log.warning("ocr_page_cap", extra={"path": str(path), "pages": len(pages),
                                               "max_pages": self.max_pages})
            pages = pages[: self.max_pages]
        out: dict[int, str] = {}
        pdf = self._pdfium.PdfDocument(str(path))
        try:
            for i in pages:
                try:
                    page = pdf[i]
                    try:
                        width, height = page.get_size()
                        scale = min(self.dpi / 72, MAX_RENDER_PX / max(width, height, 1.0))
                        image = page.render(scale=scale).to_pil()
                    finally:
                        page.close()
                    out[i] = str(self._tesseract.image_to_string(
                        image, lang=self.language, timeout=self.timeout_s))
                except Exception as exc:  # one bad page should not cost the others
                    log.warning("ocr_page_failed", extra={"path": str(path), "page": i + 1,
                                                          "error": str(exc)})
        finally:
            pdf.close()
        return out
