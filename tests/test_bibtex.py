"""FR-6: BibTeX parsing, linking, registry migration, API and CLI."""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Callable
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from typer.testing import CliRunner

from scholarrag.api.app import CSRF_HEADER, create_app
from scholarrag.cli import app as cli_app
from scholarrag.ingest.bibtex import (
    BibEntry,
    DocCandidate,
    find_doi,
    latex_to_unicode,
    link_entries,
    normalize_doi,
    normalize_title,
    parse_bibtex,
    parse_bibtex_file,
)
from scholarrag.ingest.pipeline import find_bibtex
from scholarrag.service import ScholarRAG
from scholarrag.storage.registry import Registry
from tests.conftest import GNN_PAGES, make_pdf


def _entry(key: str, title: str | None = None, doi: str | None = None) -> BibEntry:
    return BibEntry(key=key, entry_type="article", title=title, authors=(), year=None,
                    venue=None, doi=doi)


# parser ------------------------------------------------------------------
def test_parse_braced_quoted_and_bare_values() -> None:
    (e,) = parse_bibtex(
        '@Article{Key1,\n title = {A {Nested} Title},\n journal = "Nature",\n year = 2021,\n}'
    )
    assert (e.key, e.entry_type, e.title, e.venue, e.year) == (
        "Key1", "article", "A Nested Title", "Nature", 2021)


def test_parse_hash_concatenation_joins_parts() -> None:
    (e,) = parse_bibtex('@misc{k, title = {Part one } # "and two" # { three}}')
    assert e.title == "Part one and two three"


def test_parse_skips_string_comment_preamble() -> None:
    text = (
        '@string{ieee = "IEEE"}\n@comment{ignore me}\n@preamble{"x"}\n'
        "@article{only, title={Kept}}"
    )
    assert [e.key for e in parse_bibtex(text)] == ["only"]


def test_parse_entry_inside_comment_block_is_ignored() -> None:
    text = (
        "@comment{\n  example:\n  @article{commented, title={Not Real}, doi={10.1/x}}\n}\n"
        "@article{real, title={Kept}}"
    )
    assert [e.key for e in parse_bibtex(text)] == ["real"]


def test_parse_entry_inside_paren_comment_block_is_ignored() -> None:
    text = "@comment(see @article{commented, title={Not Real}})\n@article{real, title={Kept}}"
    assert [e.key for e in parse_bibtex(text)] == ["real"]


def test_parse_unclosed_comment_does_not_swallow_later_entries() -> None:
    text = "@comment{ never closed\n@article{real, title={Kept}}"
    assert [e.key for e in parse_bibtex(text)] == ["real"]


def test_parse_paren_form() -> None:
    (e,) = parse_bibtex("@book(pk, title = {Paren Book}, year = {1999})")
    assert (e.key, e.entry_type, e.title, e.year) == ("pk", "book", "Paren Book", 1999)


def test_parse_unterminated_entry_skipped_later_entries_parse() -> None:
    text = "@article{bad, title = {Never closed\n@article{good, title = {Fine}}"
    keys = [e.key for e in parse_bibtex(text)]
    assert "good" in keys and "bad" not in keys


def test_parse_entry_type_lowercased_key_preserved() -> None:
    (e,) = parse_bibtex("@InProceedings{MixedKey, booktitle={ICML}}")
    assert (e.entry_type, e.key, e.venue) == ("inproceedings", "MixedKey", "ICML")


def test_parse_arxiv_venue_fallback() -> None:
    (e,) = parse_bibtex("@misc{a, title={T}, archivePrefix={arXiv}}")
    assert e.venue == "arXiv"


def test_parse_bibtex_file_reads_utf8(tmp_path: Path) -> None:
    p = tmp_path / "x.bib"
    p.write_text("@article{k, title={Café}}", encoding="utf-8")
    assert [e.title for e in parse_bibtex_file(p)] == ["Café"]


# authors / latex ---------------------------------------------------------
def test_authors_last_first_reordered_and_others_dropped() -> None:
    (e,) = parse_bibtex("@article{k, author = {Smith, John and Jane Doe and others}}")
    assert e.authors == ("John Smith", "Jane Doe")


def test_authors_latex_accents_to_unicode() -> None:
    (e,) = parse_bibtex(
        r'@article{k, author = {M{\"o}ller, Hans and Nagy, {\H o}ri and Str{\o}m, Ola}}'
    )
    assert e.authors == ("Hans Möller", "őri Nagy", "Ola Strøm")


def test_authors_suffix_form() -> None:
    (e,) = parse_bibtex("@article{k, author = {Smith, Jr, John}}")
    assert e.authors == ("John Smith Jr",)


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        (r"\left(x\right)", r"\left(x\right)"),
        (r"\l", "ł"),
        (r"{\ss}", "ß"),
        (r"R\'esum\'e", "Résumé"),
        (r"A \& B", "A & B"),
        (r"\emph{bold}", "bold"),
        ("pp 1--2", "pp 1\N{EN DASH}2"),
    ],
)
def test_latex_to_unicode(raw: str, expected: str) -> None:
    assert latex_to_unicode(raw) == expected


# doi / title -------------------------------------------------------------
@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("https://doi.org/10.1234/ABC.5", "10.1234/abc.5"),
        ("http://dx.doi.org/10.1234/abc", "10.1234/abc"),
        ("doi: 10.1234/abc", "10.1234/abc"),
        ("10.1234/abc.", "10.1234/abc"),
        ("10.1234/abc);", "10.1234/abc"),
        ("not a doi", None),
        ("", None),
        (None, None),
    ],
)
def test_normalize_doi(raw: str | None, expected: str | None) -> None:
    assert normalize_doi(raw) == expected


def test_find_doi_in_running_text() -> None:
    text = "Some Paper. Proc. X. doi:10.1234/Abcd.5678, pp. 1-2"
    assert find_doi(text) == "10.1234/abcd.5678"


def test_find_doi_none_when_absent() -> None:
    assert find_doi("no identifiers here") is None


def test_normalize_title_folds_case_punct_accents() -> None:
    assert normalize_title("  Café: A  Study!? ") == "cafe a study"


# link_entries ------------------------------------------------------------
def test_link_doi_beats_title() -> None:
    docs = [DocCandidate("d1", "Some Title Here", doi="10.1/x"),
            DocCandidate("d2", "Different Words Entirely")]
    res = link_entries([_entry("k", "Different Words Entirely", doi="10.1/x")], docs)
    assert list(res.links) == ["d1"] and res.how == {"d1": "doi"}


def test_link_doi_entry_wins_over_earlier_title_only_entry() -> None:
    docs = [DocCandidate("d", "Attention Is All You Need", doi="10.1/attn")]
    title_only = _entry("a", "Attention Is All You Need")
    by_doi = _entry("b", "Attention Is All You Need", doi="10.1/attn")
    res = link_entries([title_only, by_doi], docs)
    assert res.links["d"].key == "b"
    assert res.how["d"] == "doi"
    assert [e.key for e in res.unmatched] == ["a"]


def test_link_exact_normalized_title() -> None:
    res = link_entries([_entry("k", "CAFÉ: a study!")], [DocCandidate("d", "cafe a study")])
    assert res.how == {"d": "title"} and res.unmatched == []


def test_link_close_match_plural() -> None:
    res = link_entries(
        [_entry("k", "Graph Neural Network for Molecule Property Prediction")],
        [DocCandidate("d", "Graph Neural Networks for Molecule Property Prediction")],
    )
    assert res.how == {"d": "close"}


def test_link_short_titles_never_close_match() -> None:
    res = link_entries([_entry("k", "Graph Net")], [DocCandidate("d", "Graph Nets")])
    assert res.links == {} and [e.key for e in res.unmatched] == ["k"]


def test_link_one_entry_per_doc() -> None:
    res = link_entries([_entry("a", "Same Title"), _entry("b", "Same Title")],
                       [DocCandidate("d", "Same Title")])
    assert res.links["d"].key == "a" and [e.key for e in res.unmatched] == ["b"]


def test_link_one_doc_per_entry() -> None:
    res = link_entries([_entry("a", "Title One")],
                       [DocCandidate("d1", "Title One"), DocCandidate("d2", "Title Two")])
    assert list(res.links) == ["d1"]


def test_link_unmatched_listed_and_titleless_entry() -> None:
    res = link_entries([_entry("x", "Nothing Like It At All"), _entry("y", None)],
                       [DocCandidate("d", "Totally Other Paper")])
    assert [e.key for e in res.unmatched] == ["x", "y"]


# registry migration ------------------------------------------------------
def _old_db(path: Path) -> None:
    con = sqlite3.connect(path)
    con.execute(
        "CREATE TABLE documents (id TEXT PRIMARY KEY, title TEXT, file_hash VARCHAR(64) UNIQUE, "
        "path TEXT, year INTEGER, tags TEXT, status VARCHAR(32), num_pages INTEGER)"
    )
    con.execute(
        "CREATE TABLE chunks (id VARCHAR NOT NULL PRIMARY KEY, doc_id VARCHAR NOT NULL "
        "REFERENCES documents (id) ON DELETE CASCADE, page INTEGER NOT NULL, section TEXT, "
        "text TEXT NOT NULL, char_start INTEGER NOT NULL, char_end INTEGER NOT NULL, "
        "seq INTEGER NOT NULL)"
    )
    con.execute(
        "INSERT INTO documents VALUES ('d1', 'Old Doc', 'h1', '/p.pdf', 2019, '[\"t\"]', "
        "'indexed', 4)"
    )
    con.commit()
    con.close()


def test_registry_migrates_old_documents_table(tmp_path: Path) -> None:
    db = tmp_path / "old.db"
    _old_db(db)
    doc = Registry(db).get_document("d1")
    assert doc is not None
    assert (doc.title, doc.year, doc.tags) == ("Old Doc", 2019, ["t"])
    assert doc.authors == []
    assert (doc.venue, doc.doi, doc.bibtex_key) == (None, None, None)


def test_registry_migration_idempotent_and_writable(tmp_path: Path) -> None:
    db = tmp_path / "old.db"
    _old_db(db)
    Registry(db)
    reg = Registry(db)  # second open must not fail on duplicate columns
    updated = reg.update_document("d1", authors=["A B"], venue="V", doi="10.1/x",
                                  bibtex_key="k")
    assert updated is not None
    assert (updated.authors, updated.venue, updated.doi, updated.bibtex_key) == (
        ["A B"], "V", "10.1/x", "k")


def test_registry_update_none_leaves_fields_unchanged(tmp_path: Path) -> None:
    db = tmp_path / "old.db"
    _old_db(db)
    reg = Registry(db)
    reg.update_document("d1", authors=["A B"], venue="V")
    doc = reg.update_document("d1", doi="10.1/x")
    assert doc is not None and (doc.authors, doc.venue) == (["A B"], "V")


# pipeline end to end -----------------------------------------------------
RAG_BIB = """
@inproceedings{lewis2020,
  title = {{Example RAG Paper}},
  author = {Lewis, Patrick and Perez, Ethan and others},
  booktitle = {NeurIPS},
  year = {2020},
}
@article{ghost, title = {A Paper That Was Never Ingested Anywhere}}
"""


def test_find_bibtex_recursive_sorted(tmp_path: Path) -> None:
    (tmp_path / "sub").mkdir()
    (tmp_path / "b.BIB").write_text("")
    (tmp_path / "sub" / "a.bib").write_text("")
    (tmp_path / "x.txt").write_text("")
    assert find_bibtex(tmp_path) == [tmp_path / "b.BIB", tmp_path / "sub" / "a.bib"]


def test_ingest_folder_links_bibtex(make_service: Callable[..., ScholarRAG], corpus: Path) -> None:
    (corpus / "refs.bib").write_text(RAG_BIB)
    svc = make_service()
    report = svc.ingest(corpus)
    assert list(report.bib_linked.values()) == ["lewis2020"]
    assert report.bib_unmatched == ["ghost"]
    doc = svc.registry.get_document(next(iter(report.bib_linked)))
    assert doc is not None
    assert doc.title == "Example RAG Paper"
    assert doc.authors == ["Patrick Lewis", "Ethan Perez"]
    assert (doc.venue, doc.year, doc.bibtex_key) == ("NeurIPS", 2020, "lewis2020")


def test_reingest_does_not_relink_or_report_linked_key(
    make_service: Callable[..., ScholarRAG], corpus: Path
) -> None:
    (corpus / "refs.bib").write_text(RAG_BIB)
    svc = make_service()
    svc.ingest(corpus)
    again = svc.ingest(corpus)
    assert again.bib_linked == {}
    assert again.bib_unmatched == ["ghost"]


def test_manual_edit_after_linking_survives_reingest(
    make_service: Callable[..., ScholarRAG], corpus: Path
) -> None:
    (corpus / "refs.bib").write_text(RAG_BIB)
    svc = make_service()
    doc_id = next(iter(svc.ingest(corpus).bib_linked))
    svc.registry.update_document(doc_id, title="X")
    svc.ingest(corpus)
    doc = svc.registry.get_document(doc_id)
    assert doc is not None and doc.title == "X" and doc.bibtex_key == "lewis2020"


def test_ingest_without_bib_reports_nothing(
    make_service: Callable[..., ScholarRAG], corpus: Path
) -> None:
    report = make_service().ingest(corpus)
    assert report.bib_linked == {} and report.bib_unmatched == []


def test_ingest_links_by_doi_when_titles_differ(
    make_service: Callable[..., ScholarRAG], tmp_path: Path
) -> None:
    folder = tmp_path / "papers"
    folder.mkdir()
    make_pdf(folder / "p.pdf", ["Totally Unrelated Heading\nSee doi:10.1234/abcd.5678 for more."])
    (folder / "refs.bib").write_text(
        "@article{byDoi, title = {Completely Different Words Here}, "
        "doi = {10.1234/ABCD.5678}, author = {Roe, Rick}}"
    )
    svc = make_service()
    report = svc.ingest(folder)
    assert list(report.bib_linked.values()) == ["byDoi"]
    doc = svc.registry.get_document(next(iter(report.bib_linked)))
    assert doc is not None
    assert (doc.doi, doc.authors, doc.title) == (
        "10.1234/abcd.5678", ["Rick Roe"], "Completely Different Words Here")


# API ---------------------------------------------------------------------
@pytest.fixture
def client(service: ScholarRAG, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> TestClient:
    monkeypatch.chdir(tmp_path)
    return TestClient(create_app(service), headers={CSRF_HEADER: "1"})


def test_api_patch_authors_venue_doi_roundtrip(client: TestClient) -> None:
    doc_id = client.get("/documents").json()[0]["id"]
    r = client.patch(f"/documents/{doc_id}", json={
        "authors": ["  Ann Lee ", "", "   ", "Bo Wu"], "venue": "ICLR", "doi": "10.9/z"})
    assert r.status_code == 200
    body = r.json()
    assert (body["authors"], body["venue"], body["doi"]) == (["Ann Lee", "Bo Wu"], "ICLR", "10.9/z")
    again = client.get(f"/documents/{doc_id}").json()
    assert again["authors"] == ["Ann Lee", "Bo Wu"] and again["venue"] == "ICLR"


def test_api_patch_without_authors_keeps_them(client: TestClient) -> None:
    doc_id = client.get("/documents").json()[0]["id"]
    client.patch(f"/documents/{doc_id}", json={"authors": ["Ann Lee"]})
    r = client.patch(f"/documents/{doc_id}", json={"venue": "V"})
    assert r.json()["authors"] == ["Ann Lee"]


# CLI ---------------------------------------------------------------------
def test_cli_ingest_prints_linked_and_unmatched(corpus: Path, tmp_path: Path) -> None:
    (corpus / "refs.bib").write_text(RAG_BIB)
    cfg = _cli_cfg(tmp_path)
    r = CliRunner().invoke(cli_app, ["--config", str(cfg), "ingest", str(corpus)])
    assert r.exit_code == 0, r.output
    assert "@ linked" in r.output and "<- lewis2020" in r.output
    assert "? no paper for BibTeX keys: ghost" in r.output


def _cli_cfg(tmp_path: Path) -> Path:
    cfg = tmp_path / "cli.yaml"
    cfg.write_text(
        f"paths:\n  db_path: {tmp_path}/cli.db\n  index_dir: {tmp_path}/idx\n"
        f"  runs_dir: {tmp_path}/runs\n"
        "embedding:\n  provider: hash\n"
    )
    return cfg


def test_cli_edit_authors_venue_doi(corpus: Path, tmp_path: Path) -> None:
    base = ["--config", str(_cli_cfg(tmp_path))]
    runner = CliRunner()
    assert runner.invoke(cli_app, [*base, "ingest", str(corpus)]).exit_code == 0
    docs = json.loads(runner.invoke(cli_app, [*base, "docs", "--json"]).output)
    r = runner.invoke(cli_app, [*base, "edit", docs[0]["id"], "--author", "Ann Lee", "-a",
                                "Bo Wu", "--venue", "V", "--doi", "10.9/z"])
    assert r.exit_code == 0, r.output
    out = json.loads(r.output[r.output.index("{"):])
    assert (out["authors"], out["venue"], out["doi"]) == (["Ann Lee", "Bo Wu"], "V", "10.9/z")


# .bib upload / link_bibtex -----------------------------------------------
BIB_NEW_TITLE = "Retrieval Augmented Generation Revisited"
UPLOAD_BIB = (
    "@inproceedings{lewis2020,\n  title = {Example RAG Paper},\n"
    "  author = {Lewis, Patrick and Perez, Ethan},\n  year = {2020},\n}\n"
    "@article{ghost, title = {A Paper That Was Never Ingested Anywhere}}\n"
)


def _rag_doc_id(service: ScholarRAG) -> str:
    return next(d.id for d in service.registry.list_documents() if d.title == "Example RAG Paper")


def test_service_link_bibtex_updates_metadata_not_index(
    service: ScholarRAG, tmp_path: Path
) -> None:
    doc_id = _rag_doc_id(service)
    before = len(service.index)
    bib = tmp_path / "refs.bib"
    bib.write_text(
        "@article{lewis2020, title = {Example RAG Paper}, author = {Lewis, Patrick}, "
        "booktitle = {NeurIPS}}\n"
    )
    report = service.link_bibtex([bib])
    assert report.bib_linked == {doc_id: "lewis2020"}
    assert len(service.index) == before
    doc = service.registry.get_document(doc_id)
    assert doc is not None and doc.authors == ["Patrick Lewis"] and doc.venue == "NeurIPS"


def test_service_link_bibtex_retrieval_carries_bibtex_title(
    service: ScholarRAG, tmp_path: Path
) -> None:
    doc_id = _rag_doc_id(service)
    service.retriever.retrieve("retrieval augmented generation")  # warm any caches
    # DOI link: the BibTeX title differs from the PDF title, so the registry title changes.
    service.registry.update_document(doc_id, doi="10.1234/rag.1")
    bib = tmp_path / "refs.bib"
    bib.write_text(f"@article{{k, title = {{{BIB_NEW_TITLE}}}, doi = {{10.1234/RAG.1}}}}\n")
    assert service.link_bibtex([bib]).bib_linked == {doc_id: "k"}
    hits = [h for h in service.retriever.retrieve("retrieval augmented generation")
            if h.doc_id == doc_id]
    assert hits and {h.title for h in hits} == {BIB_NEW_TITLE}


def test_api_upload_bib_links_and_reports(client: TestClient, service: ScholarRAG) -> None:
    doc_id = _rag_doc_id(service)
    r = client.post("/documents", files={"file": ("refs.bib", UPLOAD_BIB.encode())})
    assert r.status_code == 201
    assert r.json() == {"status": "linked", "document": None, "error": None,
                        "bib_linked": {doc_id: "lewis2020"}, "bib_unmatched": ["ghost"],
                        "ocr": False}
    docs = {d["id"]: d for d in client.get("/documents").json()}
    assert docs[doc_id]["authors"] == ["Patrick Lewis", "Ethan Perez"]
    saved = list(service.settings.paths.raw_dir.glob("*_refs.bib"))
    assert len(saved) == 1 and saved[0].read_text() == UPLOAD_BIB
    assert len(saved[0].name.split("_", 1)[0]) == 8


def test_api_upload_bib_uppercase_extension_accepted(client: TestClient) -> None:
    r = client.post("/documents", files={"file": ("REFS.BIB", UPLOAD_BIB.encode())})
    assert r.status_code == 201 and r.json()["status"] == "linked"
    assert list(r.json()["bib_linked"].values()) == ["lewis2020"]


def test_api_upload_bib_twice_does_not_relink_or_report_linked_unmatched(
    client: TestClient,
) -> None:
    files = {"file": ("refs.bib", UPLOAD_BIB.encode())}
    client.post("/documents", files=files)
    r = client.post("/documents", files={"file": ("refs.bib", UPLOAD_BIB.encode())})
    assert r.status_code == 201
    body = r.json()
    assert body["bib_linked"] == {}
    assert body["bib_unmatched"] == ["ghost"]
    assert "lewis2020" not in body["bib_unmatched"]


def test_api_upload_unsupported_type_415_lists_bib(client: TestClient) -> None:
    r = client.post("/documents", files={"file": ("x.docx", b"hi")})
    assert r.status_code == 415
    assert ".bib" in r.json()["detail"]


def test_api_upload_pdf_result_has_empty_bib_fields(client: TestClient, tmp_path: Path) -> None:
    pdf = make_pdf(tmp_path / "solo.pdf", [GNN_PAGES[0] + "\nExtra unique sentence about lipids."])
    with pdf.open("rb") as f:
        body = client.post("/documents", files={"file": ("solo.pdf", f)}).json()
    assert body["status"] == "indexed"
    assert (body["bib_linked"], body["bib_unmatched"]) == ({}, [])


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        (r"\cite{x}", "x"),
        (r"$\chi^2$", r"$\chi^2$"),
        (r"\url{a}", "a"),
        (r"\cdot", r"\cdot"),
        (r"\c{c}", "ç"),
        (r"\c c", "ç"),
        (r"\v{s}", "š"),
        (r"\H{o}", "ő"),
        (r"\"{o}", "ö"),
        (r"\'e", "é"),
    ],
)
def test_latex_to_unicode_command_vs_accent(raw: str, expected: str) -> None:
    assert latex_to_unicode(raw) == expected


def test_split_authors_protects_braced_and_handles_accents() -> None:
    from scholarrag.ingest.bibtex import _split_authors

    raw = '{Barnes and Noble} and Doe, J and M{\\"u}ller, Hans'
    assert _split_authors(raw) == ("Barnes and Noble", "J Doe", "Hans Müller")


def test_parse_bibtex_identifier_fields_keep_double_dash() -> None:
    entry = parse_bibtex(
        "@article{k, title={A--B}, doi={10.1/A--B}, url={http://x.org/a--b}, eprint={1--2}}"
    )[0]
    assert entry.doi == "10.1/a--b"
    assert entry.fields["url"] == "http://x.org/a--b"
    assert entry.fields["eprint"] == "1--2"
    assert entry.fields["title"] == "A\u2013B"


def test_parse_bibtex_malformed_input_is_linear_time() -> None:
    """Unterminated values used to rescan to EOF per entry: 80 KB took >25 s (security review)."""
    import time

    from scholarrag.ingest.bibtex import parse_bibtex

    for text in ("@a{k,t={" * 50_000, "@a{k,t={\n" * 50_000):
        start = time.perf_counter()
        assert parse_bibtex(text) == []
        assert time.perf_counter() - start < 5.0


def test_parse_bibtex_malformed_entry_keeps_neighbours() -> None:
    from scholarrag.ingest.bibtex import parse_bibtex

    text = ("@article{a, title={Good one}, author={Doe, J}}\n"
            "@article{bad, title={never closed\n"
            "@article{b, title={Second {nested} good}, year=2020}\n")
    assert [e.key for e in parse_bibtex(text)] == ["a", "b"]


_NEXT = "\n@article{b, title={Second Paper}, year={2021}}\n"


def test_parse_bibtex_line_starting_with_at_handle_keeps_entry() -> None:
    text = "@article{a,\n  note={Contact\n@alice for data},\n  title={First Paper}}" + _NEXT
    entries = parse_bibtex(text)
    assert [(e.key, e.title) for e in entries] == [("a", "First Paper"), ("b", "Second Paper")]
    assert "@alice for data" in entries[0].fields["note"]


def test_parse_bibtex_entry_quoted_inside_value_is_not_an_entry() -> None:
    text = "@article{a, note={cf. @misc{x, title={Quoted}} here}, title={First Paper}}" + _NEXT
    assert [e.key for e in parse_bibtex(text)] == ["a", "b"]


def test_parse_bibtex_unclosed_entry_still_stops_at_next_entry() -> None:
    text = "@article{a, title={Broken, year={2020}" + _NEXT
    assert [e.key for e in parse_bibtex(text)] == ["b"]
