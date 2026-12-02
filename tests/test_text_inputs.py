"""FR-7: Markdown, LaTeX and plain-text inputs."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from scholarrag.api.app import CSRF_HEADER, create_app
from scholarrag.ingest.pipeline import (
    SUPPORTED_SUFFIXES,
    extract_document,
    find_documents,
    is_supported,
)
from scholarrag.ingest.sections import detect_headings
from scholarrag.ingest.text import (
    TEXT_SUFFIXES,
    extract_text_file,
    latex_to_text,
    markdown_to_text,
)
from scholarrag.service import ScholarRAG
from tests.conftest import make_pdf

TEX = r"""\documentclass{article}
\usepackage{amsmath}
\title{A Study of \emph{Graph} Methods}
\date{March 2021}
\begin{document}
\maketitle
\begin{abstract}
We study quokka routing.
\end{abstract}
\section{Introduction}
Prior work \cite{foo} shows gains \ref{fig:a}. Accuracy was 95\% overall. % hidden remark
\section{Method}
Our approach.
\subsection{Data}
The data set.
\section*{Acknowledgements}
Thanks.
\appendix
\section{Proofs}
Details here.
\end{document}
"""

MD = """---
title: "Quokka Habitats"
date: 2022-05-01
---
# Ignored Heading

Some **bold** and *italic* and `code` with a [link text](http://x.y/z) here.

![alt text](img.png)

```python
print("hi")
```

## Zebrafish Section
Body text about zebrafish.
"""


def _tex_text() -> str:
    return latex_to_text(TEX)[0]


def test_text_suffixes_and_supported() -> None:
    assert TEXT_SUFFIXES == (".md", ".markdown", ".txt", ".tex")
    assert SUPPORTED_SUFFIXES == (".pdf", ".md", ".markdown", ".txt", ".tex")


@pytest.mark.parametrize(
    ("name", "expected"),
    [("a.PDF", True), ("a.Md", True), ("a.markdown", True), ("a.txt", True), ("a.TEX", True),
     ("a.docx", False), ("a", False)],
)
def test_is_supported_by_suffix(name: str, expected: bool) -> None:
    assert is_supported(Path(name)) is expected


# LaTeX -------------------------------------------------------------------------------------
def test_latex_title_with_nested_command() -> None:
    assert latex_to_text(TEX)[1] == "A Study of Graph Methods"


def test_latex_year_from_date() -> None:
    assert latex_to_text(TEX)[2] == 2021


def test_latex_no_title_or_date_gives_none() -> None:
    _, title, year = latex_to_text("\\begin{document}\nHello\n\\end{document}")
    assert (title, year) == (None, None)


def test_latex_preamble_dropped() -> None:
    text = _tex_text()
    assert "documentclass" not in text and "amsmath" not in text and "A Study" not in text


def test_latex_comment_removed_but_escaped_percent_kept() -> None:
    text = _tex_text()
    assert "hidden remark" not in text
    assert "95% overall." in text


def test_latex_cite_and_ref_leave_no_space_before_punctuation() -> None:
    text = _tex_text()
    assert "Prior work shows gains." in text
    assert " ." not in text


def test_latex_sections_numbered() -> None:
    lines = _tex_text().splitlines()
    for heading in ("1 Introduction", "2 Method", "2.1 Data"):
        assert heading in lines


def test_latex_starred_section_unnumbered() -> None:
    lines = _tex_text().splitlines()
    assert "Acknowledgements" in lines
    assert not any(ln.endswith("Acknowledgements") and ln != "Acknowledgements" for ln in lines)


def test_latex_appendix_sections_lettered() -> None:
    assert "A Proofs" in _tex_text().splitlines()


def test_latex_abstract_becomes_heading() -> None:
    lines = _tex_text().splitlines()
    assert "Abstract" in lines
    assert "We study quokka routing." in lines


def test_detect_headings_finds_latex_sections() -> None:
    headings = detect_headings([_tex_text()])
    titles = [h.title for h in headings]
    assert titles[:3] == ["Abstract", "Introduction", "Method"]
    assert "Data" in titles
    assert next(h for h in headings if h.title == "Data").number == "2.1"


# Markdown ----------------------------------------------------------------------------------
def test_markdown_front_matter_title_and_year() -> None:
    _, title, year = markdown_to_text(MD)
    assert (title, year) == ("Quokka Habitats", 2022)


def test_markdown_front_matter_year_key_wins_over_date() -> None:
    _, _, year = markdown_to_text("---\ntitle: T\nyear: 2019\ndate: 2020-01-01\n---\nbody")
    assert year == 2019


def test_markdown_title_falls_back_to_first_level1_heading() -> None:
    _, title, year = markdown_to_text("# My Great Paper\n\ntext\n## Sub\nmore")
    assert (title, year) == ("My Great Paper", None)


def test_markdown_level2_heading_is_not_a_title() -> None:
    assert markdown_to_text("## Only Sub\ntext")[1] is None


def test_markdown_markup_stripped() -> None:
    text = markdown_to_text(MD)[0]
    assert "Some bold and italic and code with a link text here." in text
    assert "alt text" in text
    for junk in ("**", "`", "](", "http://x.y", "img.png", "```"):
        assert junk not in text
    assert 'print("hi")' in text


def test_markdown_headings_on_own_line() -> None:
    text = markdown_to_text("intro text\n## Zebrafish Section\nbody")[0]
    assert "Zebrafish Section" in text.splitlines()
    assert "#" not in text


# .txt / entry point ------------------------------------------------------------------------
def test_txt_single_page_title_from_first_line(tmp_path: Path) -> None:
    p = tmp_path / "notes.txt"
    p.write_text("A Reasonable Title Line\nsecond line\n\nthird")
    ex = extract_text_file(p)
    assert ex.title == "A Reasonable Title Line"
    assert len(ex.pages) == 1
    assert "second line" in ex.pages[0]
    assert ex.year is None


@pytest.mark.parametrize("first", ["short", "x" * 201])
def test_txt_title_falls_back_to_stem(tmp_path: Path, first: str) -> None:
    p = tmp_path / "my_notes.txt"
    p.write_text(first + "\nmore body text here")
    assert extract_text_file(p).title == "my_notes"


def test_extract_text_file_markdown_and_tex(tmp_path: Path) -> None:
    md = tmp_path / "a.md"
    md.write_text(MD)
    tex = tmp_path / "b.tex"
    tex.write_text(TEX)
    ex_md, ex_tex = extract_text_file(md), extract_text_file(tex)
    assert (ex_md.title, ex_md.year, len(ex_md.pages)) == ("Quokka Habitats", 2022, 1)
    assert (ex_tex.title, ex_tex.year, len(ex_tex.pages)) == ("A Study of Graph Methods", 2021, 1)


def test_extract_document_dispatches_by_suffix(tmp_path: Path) -> None:
    md = tmp_path / "a.md"
    md.write_text(MD)
    pdf = make_pdf(tmp_path / "p.pdf", ["Page one text", "Page two text"])
    assert extract_document(md).title == "Quokka Habitats"
    assert len(extract_document(pdf).pages) == 2


def test_find_documents_returns_supported_sorted(tmp_path: Path) -> None:
    for name in ("b.md", "a.pdf", "c.docx", "d.TXT", "e.tex"):
        (tmp_path / name).write_text("x")
    sub = tmp_path / "sub"
    sub.mkdir()
    (sub / "f.markdown").write_text("x")
    found = find_documents(tmp_path)
    assert [p.relative_to(tmp_path).as_posix() for p in found] == \
        ["a.pdf", "b.md", "d.TXT", "e.tex", "sub/f.markdown"]


# End to end --------------------------------------------------------------------------------
@pytest.fixture
def mixed_service(
    make_service: Callable[..., ScholarRAG], corpus: Path
) -> ScholarRAG:
    (corpus / "notes.md").write_text(MD)
    (corpus / "paper.tex").write_text(TEX)
    svc = make_service()
    report = svc.ingest(corpus)
    assert report.failed == {}
    return svc


def test_ingest_mixed_folder_indexes_text_inputs(mixed_service: ScholarRAG) -> None:
    docs = {d.title: d for d in mixed_service.registry.list_documents()}
    assert len(docs) == 5
    assert docs["Quokka Habitats"].status == "indexed"
    assert docs["A Study of Graph Methods"].status == "indexed"


def test_retrieve_over_markdown_phrase_returns_md_doc(mixed_service: ScholarRAG) -> None:
    md_id = next(d.id for d in mixed_service.registry.list_documents()
                 if d.title == "Quokka Habitats")
    results = mixed_service.retriever.retrieve("zebrafish body text")
    assert results[0].doc_id == md_id
    assert results[0].page == 1


def test_text_input_chunks_all_page_one(mixed_service: ScholarRAG) -> None:
    tex_id = next(d.id for d in mixed_service.registry.list_documents()
                  if d.title == "A Study of Graph Methods")
    results = mixed_service.retriever.retrieve("quokka routing approach data set", top_k=20)
    pages = {r.page for r in results if r.doc_id in {tex_id}}
    assert pages == {1}


def test_ask_over_markdown_cites_md_doc(mixed_service: ScholarRAG) -> None:
    md_id = next(d.id for d in mixed_service.registry.list_documents()
                 if d.title == "Quokka Habitats")
    resp = mixed_service.ask("zebrafish body text")
    assert resp.retrieved_chunks[0].doc_id == md_id


# API ---------------------------------------------------------------------------------------
@pytest.fixture
def client(service: ScholarRAG, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> TestClient:
    monkeypatch.chdir(tmp_path)
    return TestClient(create_app(service), headers={CSRF_HEADER: "1"})


def test_api_upload_markdown_indexed(client: TestClient) -> None:
    r = client.post("/documents", files={"file": ("notes.md", MD.encode(), "text/markdown")})
    assert r.status_code == 201
    assert r.json()["status"] == "indexed"
    assert r.json()["document"]["title"] == "Quokka Habitats"


def test_api_upload_docx_rejected(client: TestClient) -> None:
    assert client.post("/documents", files={"file": ("x.docx", b"hi")}).status_code == 415


def test_api_serves_markdown_as_plain_text(client: TestClient) -> None:
    r = client.post("/documents", files={"file": ("notes.md", MD.encode())})
    doc_id = r.json()["document"]["id"]
    got = client.get(f"/documents/{doc_id}/pdf")
    assert got.status_code == 200
    assert got.headers["content-type"].startswith("text/plain")
    assert "charset=utf-8" in got.headers["content-type"]
    assert "Quokka Habitats" in got.text


def test_api_still_serves_pdf_as_pdf(client: TestClient, service: ScholarRAG) -> None:
    doc_id = service.registry.list_documents()[0].id
    got = client.get(f"/documents/{doc_id}/pdf")
    assert got.headers["content-type"] == "application/pdf"


def test_markdown_to_text_keeps_snake_case_and_strips_emphasis() -> None:
    body, _, _ = markdown_to_text("foo_bar_baz and _em_ and __strong__")
    assert body == "foo_bar_baz and em and strong"


def test_markdown_to_text_heading_keeps_trailing_hash() -> None:
    body, _, _ = markdown_to_text("# T\n\n## Learning in C#\n\nbody")
    assert "Learning in C#" in body


def test_markdown_to_text_fenced_comment_is_not_title_and_kept() -> None:
    body, title, _ = markdown_to_text("```\n# comment\nx_y = 1\n```\n\n# Real Title\n\nbody")
    assert title == "Real Title"
    assert "# comment\nx_y = 1" in body


def test_latex_to_text_double_backslash_is_newline() -> None:
    body, _, _ = latex_to_text("a\\\\b")
    assert body == "a\nb"


@pytest.mark.parametrize("line", ["[" * 200_000, "[a](" * 50_000, "<" * 200_000,
                                  "*a" * 100_000, "![" * 100_000])
def test_markdown_to_text_hostile_lines_are_fast(line: str) -> None:
    """A single line of "[" took ~15 min before the link regex was bounded (security review)."""
    import time

    from scholarrag.ingest.text import markdown_to_text

    start = time.perf_counter()
    markdown_to_text(line)
    assert time.perf_counter() - start < 5.0


def test_markdown_to_text_link_url_with_parentheses() -> None:
    from scholarrag.ingest.text import markdown_to_text

    body, _, _ = markdown_to_text("See [the docs](https://x.io/a_(b)) and ![fig](f.png).")
    assert body.strip() == "See the docs and fig."
