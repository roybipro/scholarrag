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


class OcrUnavailableError(RuntimeError):
    """OCR is enabled but its Python packages or the Tesseract binary are missing."""


class OcrEngine(Protocol):
    def __call__(self, path: Path, pages: Sequence[int]) -> dict[int, str]:
        """Return OCR text for the given 0-based page indices of the PDF at `path`."""
        ...


def pages_needing_ocr(pages: Sequence[str]) -> list[int]:
    return [i for i, p in enumerate(pages) if len("".join(p.split())) < MIN_PAGE_CHARS]


class TesseractOcr:
    """Render pages with pypdfium2 and read them with Tesseract (via pytesseract)."""

    def __init__(self, language: str = "eng", dpi: int = 200) -> None:
        self.language = language
        self.dpi = dpi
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
        out: dict[int, str] = {}
        pdf = self._pdfium.PdfDocument(str(path))
        try:
            for i in pages:
                image = pdf[i].render(scale=self.dpi / 72).to_pil()
                out[i] = str(self._tesseract.image_to_string(image, lang=self.language))
        finally:
            pdf.close()
        return out
