from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from scholarrag.config import with_overrides
from scholarrag.ingest.chunking import chunk_pages
from scholarrag.ingest.sections import (
    canonical_section,
    detect_headings,
    section_at,
    section_matches,
)
from scholarrag.models import Filters
from scholarrag.retrieval.embedder import HashEmbedder
from scholarrag.service import ScholarRAG
from tests.conftest import make_pdf

FILLER = "This sentence is ordinary body text about retrieval for testing. "

PAPER = [
    "A Study of Section Aware Chunking\nJane Doe and John Roe\nAbstract\n"
    + FILLER * 3
    + "\n1 Introduction\n"
    + FILLER * 4
    + "\nWe make three contributions:\n1. First Item In A Numbered List\n"
    "2. Second Item In The List\n"
    "3 0.85 0.91 0.77\n"
    "2 We found that results improve a lot.\n"
    "2 Method\n" + FILLER * 3,
    FILLER * 2
    + "\n2.1 Training Details\n"
    + FILLER * 3
    + "\n3 Results\n"
    + FILLER * 3
    + "\nReferences\n[1] A. Author. Some paper title. 2020.\n"
    "A Proofs Of The Main Theorem\n" + FILLER * 2,
]


def _titles(pages: list[str]) -> list[tuple[int, str | None, str, int]]:
    return [(h.page, h.number, h.title, h.level) for h in detect_headings(pages)]


def test_detects_numbered_unnumbered_and_appendix_headings() -> None:
    assert _titles(PAPER) == [
        (1, None, "Abstract", 1),
        (1, "1", "Introduction", 1),
        (1, "2", "Method", 1),  # list items ("1."), table rows and sentences rejected
        (2, "2.1", "Training Details", 2),
        (2, "3", "Results", 1),
        (2, None, "References", 1),
        (2, "A", "Proofs Of The Main Theorem", 1),
    ]


def test_roman_and_inline_abstract() -> None:
    pages = ["Abstract—We study things in detail here.\nI. INTRODUCTION\nText.\n"
             "II. RELATED WORK\nText.\n2 Not A Heading Here\nIII. PROPOSED METHOD\nText."]
    assert [(h.number, h.title) for h in detect_headings(pages)] == [
        (None, "Abstract"), ("I", "INTRODUCTION"), ("II", "RELATED WORK"),
        ("III", "PROPOSED METHOD"),
    ]


def test_unnumbered_paper_and_numbered_paper_body_words() -> None:
    unnumbered = ["Abstract\ntext\nIntroduction\ntext\nMethodology\nModel\ntext\nExperiments"]
    assert [h.title for h in detect_headings(unnumbered)] == [
        "Abstract", "Introduction", "Methodology", "Experiments",  # "Model" is too ambiguous
    ]
    # Once headings are numbered, a stray unnumbered "Results" line (a figure label) is not a
    # heading, but back matter like "References" still is.
    numbered = ["1 Introduction\ntext\nResults\ntext\nReferences\n[1] x"]
    assert [h.title for h in detect_headings(numbered)] == ["Introduction", "References"]


def test_numbering_must_progress() -> None:
    pages = ["5 Not The Start\n1 Introduction\ntext\n7 Skipped Ahead\n2 Method\n2.4 Fine\n"
             "3.1 Wrong Parent"]
    assert [h.number for h in detect_headings(pages)] == ["1", "2", "2.4"]


def test_canonical_names_and_matching() -> None:
    assert canonical_section("Experimental Setup") == "experiments"
    assert canonical_section("RELATED WORK") == "related_work"
    assert canonical_section("Results on GLUE") == "results"
    assert canonical_section("Patients and methods") == "method"
    assert canonical_section("Temp-R1") is None
    assert canonical_section(None) is None
    assert section_matches("Materials and Methods", ["method"])
    assert section_matches("Temp-R1", ["temp-r1"])
    assert not section_matches(None, ["method"])
    hs = detect_headings(PAPER)
    assert section_at(hs, 1, 0) is None  # title block, before any heading
    assert section_at(hs, 2, 0) == "Method"  # carries over the page break
    assert section_at(hs, 2, 10_000) == "Proofs Of The Main Theorem"


def test_section_chunks_never_span_headings() -> None:
    chunks = chunk_pages("d", PAPER, size=300, overlap=50, strategy="section",
                         min_section_chars=100)
    hs = detect_headings(PAPER)
    for c in chunks:
        inside = [h for h in hs if h.page == c.page and c.char_start < h.offset < c.char_end]
        # Only a tiny piece (< min_section_chars) may sit in front of a heading in a chunk.
        assert all(h.offset - c.char_start < 100 for h in inside), (c.id, c.text[:60])
        assert c.text == PAPER[c.page - 1][c.char_start:c.char_end]
    sections = [c.section for c in chunks]
    assert sections[0] == "Abstract"  # the short title block joined the abstract
    # The two-line references list is below min_section_chars, so it joins the appendix.
    for name in ("Abstract", "Introduction", "Method", "Results", "Proofs Of The Main Theorem"):
        assert name in sections
    assert [c.id for c in chunks[:2]] == ["d:p1:c0", "d:p1:c1"]

    fixed = chunk_pages("d", PAPER, size=300, overlap=50, strategy="fixed")
    assert any(c.section == "Method" for c in fixed)  # fixed chunks are labelled too (FR-4)
    assert any(
        h.page == c.page and c.char_start < h.offset < c.char_end for c in fixed for h in hs
    )  # ...but do span headings, which is what the section strategy fixes
    unlabelled = chunk_pages("d", PAPER, size=300, overlap=50, detect_sections=False)
    assert all(c.section is None for c in unlabelled)


def test_exclude_sections_and_tiny_pieces() -> None:
    kept = chunk_pages("d", PAPER, size=300, overlap=50, strategy="section",
                       min_section_chars=0)
    assert any(c.section == "References" for c in kept)
    chunks = chunk_pages("d", PAPER, size=300, overlap=50, strategy="section",
                         min_section_chars=0, exclude_sections=["references"])
    assert all(c.section != "References" for c in chunks)
    assert len(chunks) == len(kept) - 1
    # A heading alone at the bottom of a page joins the text above, never its own chunk.
    pages = ["1 Introduction\n" + FILLER * 4 + "\n4 Discussion", FILLER * 3]
    chunks = chunk_pages("d", pages, size=2000, overlap=0, strategy="section",
                         min_section_chars=100)
    assert all(len(c.text) > 50 for c in chunks)
    assert chunks[0].text.endswith("4 Discussion")


# service: rechunk + section filter ---------------------------------------------
@pytest.fixture
def paper_dir(corpus: Path) -> Path:
    make_pdf(corpus / "sections.pdf", PAPER, title="Section Paper")
    return corpus


def test_rechunk_keeps_doc_ids_and_relabels(make_service, paper_dir: Path) -> None:  # type: ignore[no-untyped-def]
    svc: ScholarRAG = make_service()
    svc.ingest(paper_dir)
    docs_before = {d.id for d in svc.registry.list_documents()}
    fixed_ids = {c.id for c in svc.registry.all_chunks()}

    section_settings = with_overrides(
        svc.settings, {"chunking": {"strategy": "section", "min_section_chars": 100}}
    )
    svc2 = ScholarRAG(section_settings, embedder=HashEmbedder(), llm=svc.llm)
    report = svc2.rechunk()
    assert report.documents == 4 and not report.missing
    assert {d.id for d in svc2.registry.list_documents()} == docs_before
    chunks = svc2.registry.all_chunks()
    assert report.chunks == len(chunks) == len(svc2.index)
    assert {c.id for c in chunks} != fixed_ids
    assert {"Method", "Results"} <= {c.section for c in chunks}

    hits = svc2.retriever.retrieve("ordinary body text", top_k=5,
                                   filters=Filters(sections=["method"]))
    assert hits and all(h.section == "Method" for h in hits)
    hybrid = with_overrides(section_settings, {"retrieval": {"mode": "hybrid"}})
    svc3 = ScholarRAG(hybrid, embedder=HashEmbedder(), llm=svc.llm)
    hits = svc3.retriever.retrieve("ordinary body text", top_k=5,
                                   filters=Filters(sections=["results"]))
    assert hits and all(h.section == "Results" for h in hits)


def test_rechunk_skips_missing_files(service: ScholarRAG, corpus: Path) -> None:
    (corpus / "gnn.pdf").unlink()
    gnn = next(d for d in service.registry.list_documents() if d.title == "GNN Molecules")
    before = service.registry.chunks_for(gnn.id)
    report = service.rechunk()
    assert report.missing == [gnn.path] and report.documents == 2
    assert service.registry.chunks_for(gnn.id) == before  # old chunks kept


def test_runs_record_the_index_chunking(service: ScholarRAG, paper_dir: Path,
                                        tmp_path: Path) -> None:


    assert service.index.chunking == service.settings.chunking.model_dump()
    section = with_overrides(service.settings, {"chunking": {"strategy": "section"}})
    ScholarRAG(section, embedder=HashEmbedder(), llm=service.llm).rechunk()

    # A fresh service whose config still says "fixed" evaluates the section-chunked index;
    # the run must say so, or a fixed-vs-section comparison would be mislabelled.
    fresh = ScholarRAG(service.settings, embedder=HashEmbedder(), llm=service.llm)
    gold = tmp_path / "g.jsonl"
    gold.write_text('{"question": "dense retrieval", "expected_docs": ["x"]}')
    run_dir, _ = fresh.evaluate(gold)
    cfg = yaml.safe_load((run_dir / "config.yaml").read_text())
    assert cfg["chunking"]["strategy"] == "section"
    assert not fresh.index.mixed_chunking

    fresh.ingest(paper_dir)  # new paper chunked under "fixed" -> index is now mixed
    assert fresh.index.mixed_chunking
    fresh.rebuild_index()  # re-embedding does not fix chunking...
    assert fresh.index.mixed_chunking
    fresh.rechunk()  # ...re-chunking does
    assert not fresh.index.mixed_chunking and fresh.index.chunking["strategy"] == "fixed"
