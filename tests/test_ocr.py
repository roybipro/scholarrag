from __future__ import annotations

import builtins
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pytest

from scholarrag.config import ChunkingConfig, Settings
from scholarrag.generation.llm import FakeLLM
from scholarrag.ingest.chunking import chunk_pages
from scholarrag.ingest.ocr import (
    MIN_PAGE_CHARS,
    OcrUnavailableError,
    TesseractOcr,
    ocr_text_usable,
    pages_needing_ocr,
)
from scholarrag.ingest.pipeline import Ingestor, extract_document
from scholarrag.retrieval.embedder import HashEmbedder
from scholarrag.service import ScholarRAG
from scholarrag.storage.registry import Registry
from tests.conftest import make_pdf

# clean_text flattens newlines, so a one-line body is what yields a clean title guess.
OCR_BODY = "Scanned Study of Optical Character Recognition Methods"
LONG_TEXT = "A page with a real text layer that is comfortably long enough to keep."


class FakeOcr:
    def __init__(self, texts: dict[int, str]) -> None:
        self.texts = texts
        self.calls: list[tuple[Path, list[int]]] = []

    def __call__(self, path: Path, pages: Sequence[int]) -> dict[int, str]:
        self.calls.append((path, list(pages)))
        return {i: self.texts[i] for i in pages if i in self.texts}


def _boom(path: Path, pages: Sequence[int]) -> dict[int, str]:
    raise RuntimeError("render failed")


def _unavailable(path: Path, pages: Sequence[int]) -> dict[int, str]:
    raise OcrUnavailableError("no tesseract")


def _ingestor(tmp_path: Path, ocr: Any) -> Ingestor:
    return Ingestor(Registry(tmp_path / "ocr.db"), ChunkingConfig(size=200, overlap=40), ocr)


def test_pages_needing_ocr_threshold() -> None:
    just_under = "x" * (MIN_PAGE_CHARS - 1)
    exactly = "x" * MIN_PAGE_CHARS
    pages = ["", "   \n\t ", just_under, exactly, LONG_TEXT]
    assert pages_needing_ocr(pages) == [0, 1, 2]


def test_pages_needing_ocr_ignores_whitespace_when_counting() -> None:
    spaced = " ".join("x" * (MIN_PAGE_CHARS - 1))  # many spaces, still too few characters
    assert pages_needing_ocr([spaced]) == [0]


def test_extract_document_fills_only_empty_pages(tmp_path: Path) -> None:
    pdf = make_pdf(tmp_path / "mixed.pdf", [LONG_TEXT, "", LONG_TEXT, ""])
    ocr = FakeOcr({1: "recognised text on page two of the scan",
                   3: "recognised text on page four of the scan"})
    ext = extract_document(pdf, ocr)
    assert ocr.calls == [(pdf, [1, 3])]
    assert ext.pages[0] == LONG_TEXT
    assert ext.pages[2] == LONG_TEXT
    assert ext.pages[1] == "recognised text on page two of the scan"
    assert ext.pages[3] == "recognised text on page four of the scan"
    assert ext.ocr_pages == [1, 3]


def test_extract_document_ocr_pages_sorted_zero_based(tmp_path: Path) -> None:
    pdf = make_pdf(tmp_path / "s.pdf", ["", LONG_TEXT, "", ""])

    def reversed_engine(path: Path, pages: Sequence[int]) -> dict[int, str]:
        return {i: f"recognised text on scanned page {i}" for i in sorted(pages, reverse=True)}

    assert extract_document(pdf, reversed_engine).ocr_pages == [0, 2, 3]


def test_extract_document_skips_engine_when_all_pages_have_text(tmp_path: Path) -> None:
    pdf = make_pdf(tmp_path / "full.pdf", [LONG_TEXT])
    ocr = FakeOcr({0: "never used"})
    ext = extract_document(pdf, ocr)
    assert ocr.calls == []
    assert ext.ocr_pages == []


def test_extract_document_ignores_blank_ocr_output(tmp_path: Path) -> None:
    pdf = make_pdf(tmp_path / "blank.pdf", ["", LONG_TEXT])
    ext = extract_document(pdf, FakeOcr({0: "   \n  "}))
    assert ext.pages[0] == ""
    assert ext.ocr_pages == []


def test_extract_document_without_engine_leaves_scanned_pdf_empty(tmp_path: Path) -> None:
    pdf = make_pdf(tmp_path / "scan.pdf", [""])
    ext = extract_document(pdf, None)
    assert ext.pages == [""]
    assert ext.ocr_pages == []
    assert ext.has_text is False


def test_extract_document_reguesses_title_from_ocr_text(tmp_path: Path) -> None:
    pdf = make_pdf(tmp_path / "scan.pdf", [""])
    ext = extract_document(pdf, FakeOcr({0: OCR_BODY}))
    assert ext.title == OCR_BODY


def test_extract_document_keeps_metadata_title(tmp_path: Path) -> None:
    pdf = make_pdf(tmp_path / "scan.pdf", [""], title="Metadata Title")
    ext = extract_document(pdf, FakeOcr({0: OCR_BODY}))
    assert ext.title == "Metadata Title"


def test_extract_document_generic_engine_error_keeps_original(tmp_path: Path) -> None:
    pdf = make_pdf(tmp_path / "mixed.pdf", [LONG_TEXT, ""])
    ext = extract_document(pdf, _boom)
    assert ext.pages == [LONG_TEXT, ""]
    assert ext.ocr_pages == []


def test_extract_document_propagates_ocr_unavailable(tmp_path: Path) -> None:
    pdf = make_pdf(tmp_path / "scan.pdf", [""])
    with pytest.raises(OcrUnavailableError):
        extract_document(pdf, _unavailable)


def test_ingestor_extract_drops_ocr_after_unavailable(tmp_path: Path) -> None:
    pdf = make_pdf(tmp_path / "scan.pdf", [""])
    ing = _ingestor(tmp_path, _unavailable)
    ext = ing.extract(pdf)
    assert ing.ocr is None
    assert ext.pages == [""]


def test_ingestor_logs_unavailable_once_and_still_ingests(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    a = make_pdf(tmp_path / "a.pdf", [""])
    b = make_pdf(tmp_path / "b.pdf", ["", ""])
    ing = _ingestor(tmp_path, _unavailable)
    with caplog.at_level("WARNING"):
        report = ing.ingest_paths([a, b])
    warnings = [r for r in caplog.records if r.getMessage() == "ocr_unavailable"]
    assert len(warnings) == 1
    assert ing.ocr is None
    assert report.no_text_layer == [str(a), str(b)]
    assert report.ocr_used == []
    assert report.failed == {}
    assert {d.status for d in report.added} == {"no_text_layer"}


def test_ingest_report_lists_ocr_used_and_summary_counts_it(tmp_path: Path) -> None:
    scanned = make_pdf(tmp_path / "scan.pdf", [""])
    normal = make_pdf(tmp_path / "normal.pdf", [LONG_TEXT * 2])
    ing = _ingestor(tmp_path, FakeOcr({0: OCR_BODY}))
    report = ing.ingest_paths([scanned, normal])
    assert report.ocr_used == [str(scanned)]
    assert report.summary()["ocr_used"] == 1
    assert report.no_text_layer == []
    assert [d.status for d in report.added] == ["indexed", "indexed"]
    assert report.added[0].title == OCR_BODY


def test_ingest_without_ocr_flags_scanned_pdf(tmp_path: Path) -> None:
    scanned = make_pdf(tmp_path / "scan.pdf", [""])
    report = _ingestor(tmp_path, None).ingest_paths([scanned])
    assert report.no_text_layer == [str(scanned)]
    assert report.ocr_used == []
    assert report.summary()["ocr_used"] == 0
    assert report.added[0].status == "no_text_layer"


def test_ingest_with_failing_engine_still_flags_no_text_layer(tmp_path: Path) -> None:
    scanned = make_pdf(tmp_path / "scan.pdf", [""])
    report = _ingestor(tmp_path, _boom).ingest_paths([scanned])
    assert report.no_text_layer == [str(scanned)]
    assert report.failed == {}


def test_tesseract_load_raises_when_pytesseract_missing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setitem(sys.modules, "pytesseract", None)  # makes `import pytesseract` fail
    monkeypatch.setitem(sys.modules, "pypdfium2", object())
    with pytest.raises(OcrUnavailableError, match="pytesseract"):
        TesseractOcr()._load()


def test_tesseract_load_raises_when_pypdfium2_missing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    real_import = builtins.__import__

    def fake_import(name: str, *args: Any, **kwargs: Any) -> Any:
        if name == "pypdfium2":
            raise ImportError("no pypdfium2", name=name)
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", fake_import)
    with pytest.raises(OcrUnavailableError, match="pypdfium2"):
        TesseractOcr()._load()


def test_tesseract_call_propagates_unavailable(monkeypatch: pytest.MonkeyPatch,
                                               tmp_path: Path) -> None:
    monkeypatch.setitem(sys.modules, "pytesseract", None)
    monkeypatch.setitem(sys.modules, "pypdfium2", object())
    with pytest.raises(OcrUnavailableError):
        TesseractOcr()(tmp_path / "x.pdf", [0])


def _service(settings: Settings, **kwargs: Any) -> ScholarRAG:
    return ScholarRAG(settings, embedder=HashEmbedder(),
                      llm=FakeLLM(lambda s, u: "x"), **kwargs)


def test_service_ingest_uses_injected_ocr(settings: Settings, tmp_path: Path) -> None:
    pdf = make_pdf(tmp_path / "scan.pdf", [""])
    ocr = FakeOcr({0: OCR_BODY})
    report = _service(settings, ocr=ocr).ingest(paths=[pdf])
    assert ocr.calls == [(pdf, [0])]
    assert report.ocr_used == [str(pdf)]
    assert report.summary()["ocr_used"] == 1


def test_service_rechunk_passes_ocr_to_extraction(settings: Settings, tmp_path: Path) -> None:
    pdf = make_pdf(tmp_path / "mixed.pdf", [LONG_TEXT, ""])
    ocr = FakeOcr({1: OCR_BODY})
    svc = _service(settings, ocr=ocr)
    svc.ingest(paths=[pdf])
    svc.rechunk()
    assert ocr.calls == [(pdf, [1]), (pdf, [1])]


def test_service_builds_tesseract_when_enabled(settings: Settings) -> None:
    enabled = Settings.model_validate(
        {**settings.model_dump(), "ocr": {"enabled": True, "language": "deu", "dpi": 300}}
    )
    svc = _service(enabled)
    assert isinstance(svc.ocr, TesseractOcr)
    assert (svc.ocr.language, svc.ocr.dpi) == ("deu", 300)


def test_service_has_no_ocr_by_default(settings: Settings) -> None:
    assert _service(settings).ocr is None


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("", False),
        ("short", False),
        (r"#@!$%^&*()_+{}|:<>?~`-=[]\;',./" * 3, False),
        ("This is a perfectly normal sentence recognised from a scanned page.", True),
    ],
)
def test_ocr_text_usable(text: str, expected: bool) -> None:
    assert ocr_text_usable(text) is expected


def test_extract_document_ignores_unusable_ocr_output(tmp_path: Path) -> None:
    pdf = make_pdf(tmp_path / "noise.pdf", ["", LONG_TEXT])
    ext = extract_document(pdf, FakeOcr({0: "#@!$%^&*()_+{}|:<>?~" * 5}))
    assert ext.pages[0] == ""
    assert ext.ocr_pages == []


def test_tesseract_call_keeps_other_pages_when_one_render_fails(tmp_path: Path) -> None:
    class _Image:
        def __init__(self, i: int) -> None:
            self.i = i

    class _Bitmap:
        def __init__(self, i: int) -> None:
            self.i = i

        def to_pil(self) -> _Image:
            return _Image(self.i)

    class _Page:
        def __init__(self, i: int) -> None:
            self.i = i

        def get_size(self) -> tuple[float, float]:
            return (612.0, 792.0)  # US Letter, in points

        def close(self) -> None:
            pass

        def render(self, scale: float) -> _Bitmap:
            if self.i == 1:
                raise RuntimeError("render failed")
            return _Bitmap(self.i)

    class _Doc:
        def __init__(self, path: str) -> None:
            self.closed = False

        def __getitem__(self, i: int) -> _Page:
            return _Page(i)

        def close(self) -> None:
            self.closed = True

    class _Pdfium:
        PdfDocument = _Doc

    class _Tess:
        def image_to_string(self, image: _Image, lang: str, timeout: float = 0) -> str:
            return f"text {image.i} {lang}"

    ocr = TesseractOcr(language="eng")
    ocr._pdfium, ocr._tesseract = _Pdfium(), _Tess()
    assert ocr(tmp_path / "x.pdf", [0, 1, 2]) == {0: "text 0 eng", 2: "text 2 eng"}


def test_service_rechunk_keeps_old_chunks_when_extraction_yields_no_text(
    settings: Settings, tmp_path: Path
) -> None:
    scanned = make_pdf(tmp_path / "scan.pdf", [""])
    normal = make_pdf(tmp_path / "normal.pdf", [LONG_TEXT * 2])
    svc = _service(settings, ocr=FakeOcr({0: OCR_BODY}))
    svc.ingest(paths=[scanned, normal])
    docs = {Path(d.path).name: d.id for d in svc.registry.list_documents()}
    before = [c.id for c in svc.registry.chunks_for(docs["scan.pdf"])]
    assert before
    svc.ocr = None
    report = svc.rechunk()
    assert report.missing == [str(scanned)]
    assert report.documents == 1
    assert [c.id for c in svc.registry.chunks_for(docs["scan.pdf"])] == before


# retry_ocr (FR-5) --------------------------------------------------------
UNIQUE_BODY = "Scanned Zeppelin Aerodynamics Treatise on Buoyancy"
NOISE = "#@!$%^&*()_+{}|:<>?~" * 5


def _scanned_service(settings: Settings, tmp_path: Path, name: str = "scan") -> tuple[
    ScholarRAG, Path, str
]:
    pdf = make_pdf(tmp_path / f"{name}.pdf", [""])
    svc = _service(settings)
    svc.ingest(paths=[pdf])
    doc = svc.registry.list_documents()[0]
    assert doc.status == "no_text_layer"
    return svc, pdf, doc.id


def test_retry_ocr_raises_when_ocr_off(settings: Settings, tmp_path: Path) -> None:
    svc, _, _ = _scanned_service(settings, tmp_path)
    with pytest.raises(OcrUnavailableError):
        svc.retry_ocr()


def test_retry_ocr_indexes_scanned_document(settings: Settings, tmp_path: Path) -> None:
    svc, _, doc_id = _scanned_service(settings, tmp_path)
    assert svc.registry.chunks_for(doc_id) == []
    svc.ocr = FakeOcr({0: UNIQUE_BODY})
    report = svc.retry_ocr()
    chunks = svc.registry.chunks_for(doc_id)
    assert report.fixed == [doc_id]
    assert report.still_empty == []
    assert report.missing == []
    assert report.chunks == len(chunks) > 0
    doc = svc.registry.list_documents()[0]
    assert (doc.id, doc.status) == (doc_id, "indexed")
    assert set(c.id for c in chunks) <= set(svc.index.chunk_ids)


def test_retry_ocr_makes_text_retrievable(settings: Settings, tmp_path: Path) -> None:
    svc, _, doc_id = _scanned_service(settings, tmp_path)
    assert svc.retriever.retrieve("Zeppelin aerodynamics") == []
    svc.ocr = FakeOcr({0: UNIQUE_BODY})
    svc.retry_ocr()
    hits = svc.retriever.retrieve("Zeppelin aerodynamics")
    assert [h.doc_id for h in hits] == [doc_id]
    assert "Zeppelin" in hits[0].text


def test_retry_ocr_persists_index_to_disk(settings: Settings, tmp_path: Path) -> None:
    svc, _, doc_id = _scanned_service(settings, tmp_path)
    svc.ocr = FakeOcr({0: UNIQUE_BODY})
    svc.retry_ocr()
    fresh = _service(settings)
    ids = {c.id for c in fresh.registry.chunks_for(doc_id)}
    assert ids and ids <= set(fresh.index.chunk_ids)


def test_retry_ocr_replaces_file_stem_title(settings: Settings, tmp_path: Path) -> None:
    svc, _, _ = _scanned_service(settings, tmp_path)
    assert svc.registry.list_documents()[0].title == "scan"
    svc.ocr = FakeOcr({0: OCR_BODY})
    svc.retry_ocr()
    assert svc.registry.list_documents()[0].title == OCR_BODY


def test_retry_ocr_keeps_user_set_title(settings: Settings, tmp_path: Path) -> None:
    svc, _, doc_id = _scanned_service(settings, tmp_path)
    svc.registry.update_document(doc_id, title="My Own Title")
    svc.ocr = FakeOcr({0: OCR_BODY})
    svc.retry_ocr()
    doc = svc.registry.list_documents()[0]
    assert (doc.title, doc.status) == ("My Own Title", "indexed")


def test_retry_ocr_leaves_indexed_documents_untouched(
    settings: Settings, tmp_path: Path
) -> None:
    normal = make_pdf(tmp_path / "normal.pdf", [LONG_TEXT * 2])
    svc = _service(settings)
    svc.ingest(paths=[normal])
    before = [c.id for c in svc.registry.all_chunks()]
    svc.ocr = FakeOcr({0: OCR_BODY})
    report = svc.retry_ocr()
    assert (report.fixed, report.still_empty, report.missing, report.chunks) == ([], [], [], 0)
    assert svc.ocr.calls == []
    assert [c.id for c in svc.registry.all_chunks()] == before


def test_retry_ocr_reports_still_empty_for_noise(settings: Settings, tmp_path: Path) -> None:
    svc, _, doc_id = _scanned_service(settings, tmp_path)
    svc.ocr = FakeOcr({0: NOISE})
    report = svc.retry_ocr()
    assert report.still_empty == [doc_id]
    assert report.fixed == []
    assert report.chunks == 0
    assert svc.registry.list_documents()[0].status == "no_text_layer"
    assert svc.registry.chunks_for(doc_id) == []


def test_retry_ocr_reports_missing_when_file_deleted(
    settings: Settings, tmp_path: Path
) -> None:
    svc, pdf, _ = _scanned_service(settings, tmp_path)
    pdf.unlink()
    svc.ocr = FakeOcr({0: OCR_BODY})
    report = svc.retry_ocr()
    assert report.missing == [str(pdf)]
    assert report.fixed == []
    assert svc.ocr.calls == []


def test_retry_ocr_reports_missing_when_file_changed(
    settings: Settings, tmp_path: Path
) -> None:
    svc, pdf, _ = _scanned_service(settings, tmp_path)
    make_pdf(pdf, ["", ""])
    svc.ocr = FakeOcr({0: OCR_BODY})
    report = svc.retry_ocr()
    assert report.missing == [str(pdf)]
    assert report.fixed == []


def test_retry_ocr_is_idempotent(settings: Settings, tmp_path: Path) -> None:
    svc, _, doc_id = _scanned_service(settings, tmp_path)
    svc.ocr = FakeOcr({0: OCR_BODY})
    assert svc.retry_ocr().fixed == [doc_id]
    index_ids = list(svc.index.chunk_ids)
    second = svc.retry_ocr()
    assert (second.fixed, second.still_empty, second.missing, second.chunks) == ([], [], [], 0)
    assert svc.index.chunk_ids == index_ids


def test_retry_ocr_mixed_documents(settings: Settings, tmp_path: Path) -> None:
    svc = _service(settings)
    good = make_pdf(tmp_path / "good.pdf", [""])
    bad = make_pdf(tmp_path / "bad.pdf", ["", ""])
    svc.ingest(paths=[good, bad])
    ids = {Path(d.path).name: d.id for d in svc.registry.list_documents()}
    svc.ocr = lambda path, pages: (
        {0: OCR_BODY} if path.name == "good.pdf" else {0: NOISE}
    )
    report = svc.retry_ocr()
    assert report.fixed == [ids["good.pdf"]]
    assert report.still_empty == [ids["bad.pdf"]]


def test_registry_update_document_sets_status(tmp_path: Path) -> None:
    pdf = make_pdf(tmp_path / "scan.pdf", [""])
    reg = Registry(tmp_path / "r.db")
    Ingestor(reg, ChunkingConfig(size=200, overlap=40), None).ingest_paths([pdf])
    doc = reg.list_documents()[0]
    updated = reg.update_document(doc.id, status="indexed")
    assert updated is not None and updated.status == "indexed"
    assert updated.title == doc.title


def test_cli_ocr_fails_when_ocr_off(settings: Settings, tmp_path: Path) -> None:
    from typer.testing import CliRunner

    from scholarrag.cli import app as cli_app

    cfg = tmp_path / "cfg.yaml"
    cfg.write_text(
        f"paths:\n  data_dir: {tmp_path / 'data'}\n  db_path: {tmp_path / 'data/c.db'}\n"
        f"  index_dir: {tmp_path / 'data/idx'}\n  raw_dir: {tmp_path / 'data/raw'}\n"
        f"  runs_dir: {tmp_path / 'runs'}\n"
        "embedding:\n  provider: hash\nocr:\n  enabled: false\n"
    )
    r = CliRunner().invoke(cli_app, ["--config", str(cfg), "ocr"])
    assert r.exit_code == 1
    assert "OCR is off" in r.output


def test_cli_ocr_reports_counts_and_problems(
    settings: Settings, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from typer.testing import CliRunner

    import scholarrag.cli as cli
    from scholarrag.cli import app as cli_app

    good = make_pdf(tmp_path / "good.pdf", [""])
    empty = make_pdf(tmp_path / "empty.pdf", ["", ""])
    gone = make_pdf(tmp_path / "gone.pdf", ["", "", ""])
    svc = _service(settings)
    svc.ingest(paths=[good, empty, gone])
    ids = {Path(d.path).name: d.id for d in svc.registry.list_documents()}
    gone.unlink()
    svc.ocr = lambda path, pages: {0: OCR_BODY if path.name == "good.pdf" else NOISE}
    monkeypatch.setattr(cli, "_service", lambda ctx, overrides=None: svc)
    r = CliRunner().invoke(cli_app, ["ocr"])
    assert r.exit_code == 0, r.output
    lines = r.output.splitlines()
    assert lines[0].startswith("OCR'd 1 papers into ")
    assert f"  still no usable text: {ids['empty.pdf']}" in lines
    assert f"  skipped, source file missing or changed: {gone}" in lines


# OCR provenance flag -----------------------------------------------------
def test_chunk_pages_marks_only_ocr_pages() -> None:
    pages = ["first page of plain text " * 4, "second page scanned " * 4, "third page text " * 4]
    chunks = chunk_pages("d", pages, size=200, overlap=40, ocr_pages={1})
    assert {c.page for c in chunks} == {1, 2, 3}
    assert {c.page for c in chunks if c.ocr} == {2}
    assert all(not c.ocr for c in chunks if c.page != 2)


def test_chunk_pages_defaults_to_no_ocr() -> None:
    chunks = chunk_pages("d", ["some text on a page " * 4], size=200, overlap=40)
    assert chunks
    assert [c.ocr for c in chunks] == [False] * len(chunks)


def test_ingest_flags_only_scanned_page_chunks(tmp_path: Path) -> None:
    pdf = make_pdf(tmp_path / "mixed.pdf", [LONG_TEXT, ""])
    ing = _ingestor(tmp_path, FakeOcr({1: UNIQUE_BODY}))
    ing.ingest_paths([pdf])
    chunks = ing.registry.all_chunks()
    assert {c.page for c in chunks if c.ocr} == {2}
    assert {c.page for c in chunks if not c.ocr} == {1}


def test_registry_migrates_chunks_table_without_ocr_column(tmp_path: Path) -> None:
    import sqlite3

    db = tmp_path / "old.db"
    Registry(db)
    con = sqlite3.connect(db)
    con.execute("ALTER TABLE chunks DROP COLUMN ocr")
    cols = [r[1] for r in con.execute("PRAGMA table_info(chunks)")]
    assert "ocr" not in cols
    con.commit()
    con.close()
    reg = Registry(db)
    con = sqlite3.connect(db)
    assert "ocr" in [r[1] for r in con.execute("PRAGMA table_info(chunks)")]
    con.close()
    assert reg.all_chunks() == []


def test_registry_migration_reads_old_chunk_rows_as_not_ocr(tmp_path: Path) -> None:
    import sqlite3

    pdf = make_pdf(tmp_path / "n.pdf", [LONG_TEXT * 2])
    db = tmp_path / "old.db"
    ing = Ingestor(Registry(db), ChunkingConfig(size=200, overlap=40), None)
    ing.ingest_paths([pdf])
    n = len(ing.registry.all_chunks())
    assert n > 0
    ing.registry.engine.dispose()
    con = sqlite3.connect(db)
    con.execute("ALTER TABLE chunks DROP COLUMN ocr")
    con.commit()
    con.close()
    chunks = Registry(db).all_chunks()
    assert len(chunks) == n
    assert [c.ocr for c in chunks] == [False] * n


def test_retry_ocr_marks_chunks_as_ocr(settings: Settings, tmp_path: Path) -> None:
    svc, _, doc_id = _scanned_service(settings, tmp_path)
    svc.ocr = FakeOcr({0: UNIQUE_BODY})
    svc.retry_ocr()
    chunks = svc.registry.chunks_for(doc_id)
    assert chunks
    assert [c.ocr for c in chunks] == [True] * len(chunks)


def test_rechunk_keeps_ocr_flag(settings: Settings, tmp_path: Path) -> None:
    pdf = make_pdf(tmp_path / "mixed.pdf", [LONG_TEXT, ""])
    svc = _service(settings, ocr=FakeOcr({1: UNIQUE_BODY}))
    svc.ingest(paths=[pdf])
    svc.rechunk()
    chunks = svc.registry.all_chunks()
    assert {c.page for c in chunks if c.ocr} == {2}
    assert {c.page for c in chunks if not c.ocr} == {1}


def _ask_service(settings: Settings, tmp_path: Path) -> ScholarRAG:
    scanned = make_pdf(tmp_path / "scan.pdf", [""])
    normal = make_pdf(tmp_path / "normal.pdf",
                      ["Plain narwhal tusk dentition study with a real text layer."] * 1)
    svc = ScholarRAG(settings, embedder=HashEmbedder(),
                     llm=FakeLLM(lambda s, u: "It is stated in the source [1]."),
                     ocr=FakeOcr({0: UNIQUE_BODY}))
    svc.ingest(paths=[scanned, normal])
    return svc


def test_answer_citation_carries_ocr_flag(settings: Settings, tmp_path: Path) -> None:
    svc = _ask_service(settings, tmp_path)
    ocr_resp = svc.ask("Zeppelin aerodynamics buoyancy treatise", top_k=1, check=False)
    assert [(c.page, c.ocr) for c in ocr_resp.citations] == [(1, True)]
    text_resp = svc.ask("narwhal tusk dentition", top_k=1, check=False)
    assert [(c.page, c.ocr) for c in text_resp.citations] == [(1, False)]


def test_print_answer_marks_ocr_citations(
    settings: Settings, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    from scholarrag.cli import _print_answer

    svc = _ask_service(settings, tmp_path)
    ocr_resp = svc.ask("Zeppelin aerodynamics buoyancy treatise", top_k=1, check=False)
    _print_answer(ocr_resp.model_dump())
    assert ", p.1 [OCR]  (" in capsys.readouterr().out
    text_resp = svc.ask("narwhal tusk dentition", top_k=1, check=False)
    _print_answer(text_resp.model_dump())
    out = capsys.readouterr().out
    assert ", p.1  (" in out
    assert "[OCR]" not in out
