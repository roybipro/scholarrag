from __future__ import annotations

import itertools
import shutil
from pathlib import Path

import pytest

from scholarrag.ingest.chunking import chunk_pages, split_text
from scholarrag.ingest.pdf import clean_text, extract_pdf
from scholarrag.service import ScholarRAG
from tests.conftest import RAG_PAGES, make_pdf


def test_split_text_covers_text_with_overlap() -> None:
    text = " ".join(f"word{i}" for i in range(400))
    spans = split_text(text, size=200, overlap=50)
    assert spans[0][0] == 0
    assert spans[-1][1] == len(text)
    for (s1, e1), (s2, _e2) in itertools.pairwise(spans):
        assert s2 < e1, "consecutive chunks should overlap"
        assert s2 > s1, "chunking must make progress"
        assert e1 - s1 <= 200
    # chunks begin and end on word boundaries
    for s, e in spans:
        assert text[s] != " " and text[e - 1] != " "
        assert s == 0 or text[s - 1] == " "


def test_split_text_rejects_bad_overlap() -> None:
    with pytest.raises(ValueError):
        split_text("abc", size=100, overlap=100)


def test_chunks_keep_page_and_ids() -> None:
    chunks = chunk_pages("d_x", ["page one text " * 30, "", "page three"], size=120, overlap=20)
    assert {c.page for c in chunks} == {1, 3}
    assert all(c.id.startswith("d_x:p") for c in chunks)
    assert len({c.id for c in chunks}) == len(chunks)
    for c in chunks:
        assert c.char_end - c.char_start == len(c.text)


def test_clean_text_joins_hyphenation() -> None:
    assert clean_text("halluci-\nnation   rate") == "hallucination rate"


def test_extract_pdf_pages_and_title(tmp_path: Path) -> None:
    pdf = make_pdf(tmp_path / "p.pdf", RAG_PAGES, title="Example RAG Paper")
    ext = extract_pdf(pdf)
    assert ext.title == "Example RAG Paper"
    assert ext.year == 2023
    assert len(ext.pages) == 2
    assert "Dense retrieval reduces hallucination" in ext.pages[0]


def test_title_falls_back_to_first_line(tmp_path: Path) -> None:
    pdf = make_pdf(tmp_path / "p.pdf", ["Hybrid Sparse and Dense Retrieval Study\nbody text"])
    assert extract_pdf(pdf).title == "Hybrid Sparse and Dense Retrieval Study"


def test_ingest_is_idempotent_and_robust(make_service, corpus: Path) -> None:  # type: ignore[no-untyped-def]
    shutil.copy(corpus / "rag.pdf", corpus / "rag_copy.pdf")  # duplicate content
    (corpus / "broken.pdf").write_bytes(b"%PDF-1.4 this is not a real pdf")
    make_pdf(corpus / "scanned.pdf", [""])  # no text layer
    (corpus / "notes.docx").write_text("ignored")  # unsupported type

    svc: ScholarRAG = make_service()
    report = svc.ingest(corpus, tags=["rag"])
    assert len(report.added) == 4  # rag, hybrid, gnn, scanned
    assert len(report.skipped_duplicates) == 1
    assert list(report.failed) == [str(corpus / "broken.pdf")]
    assert report.no_text_layer == [str(corpus / "scanned.pdf")]
    n_index = len(svc.index)
    assert n_index == len(report.new_chunks) > 0

    again = svc.ingest(corpus)
    assert again.added == []
    assert len(again.skipped_duplicates) == 5
    assert len(svc.index) == n_index

    docs = {d.title: d for d in svc.registry.list_documents()}
    assert docs["Example RAG Paper"].tags == ["rag"]
    statuses = {d.status for d in docs.values()}
    assert statuses == {"indexed", "no_text_layer"}


def test_missing_folder_raises(make_service, tmp_path: Path) -> None:  # type: ignore[no-untyped-def]
    with pytest.raises(FileNotFoundError):
        make_service().ingest(tmp_path / "nope")


def test_title_guess_skips_venue_headers() -> None:
    from scholarrag.ingest.pdf import _guess_title

    page = (
        "Findings of the Association for Computational Linguistics: ACL 2026, pages 1\u20139\n"
        "July 2-7, 2026 \u00a92026 Association for Computational Linguistics\n"
        "TempTool-R1: Tool-Augmented Reinforcement Learning for Temporal\n"
        "Knowledge Graph Question Answering\n"
        "Zicheng Huang1,2, Yajuan Tong1,2\n"
    )
    want = ("TempTool-R1: Tool-Augmented Reinforcement Learning for Temporal "
            "Knowledge Graph Question Answering")
    assert _guess_title(None, page, "f") == want
    page2 = ("Proceedings of the 64th Annual Meeting of the ACL (Volume 1: Long Papers), "
             "pages 25826\u201325845\narXiv:2601.00001v2 [cs.CL]\n"
             "Temp-R1: An Autonomous Agent\nJane Doe, John Roe\n")
    assert _guess_title(None, page2, "f") == "Temp-R1: An Autonomous Agent"  # short: no join
    assert _guess_title("Real Metadata Title", page2, "f") == "Real Metadata Title"
