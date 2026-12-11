"""Paper summaries (US-7): passage selection, `ScholarRAG.summarize`, `POST /summarize`, CLI."""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from typer.testing import CliRunner

from scholarrag.api.app import CSRF_HEADER, create_app
from scholarrag.cli import app as cli_app
from scholarrag.generation.llm import FakeLLM, LLMError
from scholarrag.generation.prompt import REFUSAL
from scholarrag.generation.summary import select_passages
from scholarrag.models import Chunk, DocumentInfo
from scholarrag.service import NoTextError, ScholarRAG


def _chunk(i: int, section: str | None = None) -> Chunk:
    return Chunk(id=f"c{i:03d}", doc_id="d", page=1, section=section,
                 text=f"text {i}", char_start=i * 10, char_end=i * 10 + 9)


def _ids(chunks: list[Chunk]) -> list[str]:
    return [c.id for c in chunks]


# select_passages ---------------------------------------------------------------------------
@pytest.mark.parametrize("limit", [1, 3, 7, 12])
def test_select_passages_never_exceeds_limit(limit: int) -> None:
    chunks = [_chunk(i, "Method" if i < 20 else "Results") for i in range(30)]
    assert len(select_passages(chunks, limit)) == limit


@pytest.mark.parametrize("limit", [6, 7, 100])
def test_select_passages_returns_everything_when_limit_covers_chunks(limit: int) -> None:
    chunks = [_chunk(0, "Abstract"), _chunk(1, "Method"), _chunk(2, "Method"),
              _chunk(3, "Results"), _chunk(4, "Conclusion"), _chunk(5, None)]
    assert _ids(select_passages(chunks, limit)) == _ids(chunks)


def test_select_passages_is_in_reading_order_without_duplicates() -> None:
    chunks = [_chunk(0, "Introduction"), _chunk(1, "Method"), _chunk(2, "Results"),
              _chunk(3, "Method"), _chunk(4, "Results"), _chunk(5, "Conclusion"),
              _chunk(6, "Introduction")]
    picked = _ids(select_passages(chunks, 5))
    assert picked == sorted(picked)
    assert len(set(picked)) == len(picked) == 5


def test_select_passages_short_sections_are_not_crowded_out_by_long_method() -> None:
    chunks = [_chunk(0, "Abstract")]
    chunks += [_chunk(i, "Method") for i in range(1, 41)]
    chunks += [_chunk(41, "Results"), _chunk(42, "Conclusion")]
    picked = _ids(select_passages(chunks, 5))
    assert len(picked) == 5
    assert {"c000", "c041", "c042"} <= set(picked)
    assert sum(1 for c in picked if c not in {"c000", "c041", "c042"}) == 2


def test_select_passages_excludes_references_acknowledgments_and_appendix() -> None:
    chunks = [_chunk(0, "Abstract"), _chunk(1, "Method"), _chunk(2, "References"),
              _chunk(3, "Acknowledgments"), _chunk(4, "Appendix")]
    assert _ids(select_passages(chunks, 10)) == ["c000", "c001"]


def test_select_passages_returns_back_matter_when_nothing_else_exists() -> None:
    chunks = [_chunk(0, "References"), _chunk(1, "References"), _chunk(2, "Appendix")]
    assert _ids(select_passages(chunks, 10)) == ["c000", "c001", "c002"]


def test_select_passages_without_sections_spreads_evenly_with_first_and_last() -> None:
    chunks = [_chunk(i) for i in range(21)]
    assert _ids(select_passages(chunks, 5)) == ["c000", "c005", "c010", "c015", "c020"]


def test_select_passages_reads_the_end_of_the_body_when_the_conclusion_is_unlabelled() -> None:
    # A fixed-size chunk takes the label of the section it starts in, so a short conclusion
    # can sit inside the last "Method" chunk, just before the references.
    chunks = [_chunk(0)] + [_chunk(i, "Method") for i in range(1, 20)]
    chunks += [_chunk(i, "References") for i in range(20, 25)]
    for limit in (2, 3, 5, 10):
        picked = _ids(select_passages(chunks, limit))
        assert len(picked) == limit
        assert picked[0] == "c000"
        assert picked[-1] == "c019"


@pytest.mark.parametrize("size", range(1, 25))
def test_select_passages_fills_the_limit_at_every_size(size: int) -> None:
    chunks = [_chunk(i, ("Method", "Results", None)[i % 3]) for i in range(size)]
    for limit in range(1, size + 1):
        assert len(set(_ids(select_passages(chunks, limit)))) == limit


def test_select_passages_limit_one_without_sections_is_first_chunk() -> None:
    chunks = [_chunk(i) for i in range(9)]
    assert _ids(select_passages(chunks, 1)) == ["c000"]


@pytest.mark.parametrize("limit", [0, -3])
def test_select_passages_rejects_limit_below_one(limit: int) -> None:
    with pytest.raises(ValueError):
        select_passages([_chunk(0)], limit)


# service.summarize -------------------------------------------------------------------------
def _by_title(service: ScholarRAG) -> dict[str, str]:
    return {d.title: d.id for d in service.registry.list_documents()}


def _add_empty_doc(service: ScholarRAG, doc_id: str = "scan1") -> str:
    service.registry.add_document(
        DocumentInfo(id=doc_id, title="Scanned Paper", file_hash=f"hash-{doc_id}",
                     path="scan.pdf"), [])
    return doc_id


def test_service_summarize_one_entry_per_paper_in_request_order(service: ScholarRAG) -> None:
    ids = _by_title(service)
    order = [ids["GNN Molecules"], ids["Example RAG Paper"]]
    result = service.summarize(order)
    assert [p.doc_id for p in result.papers] == order
    assert [p.title for p in result.papers] == ["GNN Molecules", "Example RAG Paper"]


def test_service_summarize_duplicate_ids_collapse(service: ScholarRAG,
                                                  fake_llm: FakeLLM) -> None:
    ids = _by_title(service)
    a, b = ids["Example RAG Paper"], ids["GNN Molecules"]
    result = service.summarize([a, b, a, b], check=False)
    assert [p.doc_id for p in result.papers] == [a, b]
    assert len(fake_llm.calls) == 2


def test_service_summarize_reads_and_cites_only_its_own_paper(service: ScholarRAG) -> None:
    result = service.summarize(list(_by_title(service).values()))
    assert len(result.papers) == 3
    for paper in result.papers:
        resp = paper.response
        assert resp.retrieved_chunks
        assert {c.doc_id for c in resp.retrieved_chunks} == {paper.doc_id}
        assert resp.citations
        assert {c.doc_id for c in resp.citations} == {paper.doc_id}


def test_service_summarize_counts_passages_read_and_total(service: ScholarRAG) -> None:
    rag = _by_title(service)["Example RAG Paper"]
    total = len(service.registry.chunks_for(rag))
    assert total >= 2
    full = service.summarize([rag], passages=100).papers[0]
    assert (full.passages_read, full.passages_total) == (total, total)
    one = service.summarize([rag], passages=1).papers[0]
    assert (one.passages_read, one.passages_total) == (1, total)
    assert len(one.response.retrieved_chunks) == 1


def test_service_summarize_unknown_id_raises_key_error_before_any_llm_call(
    service: ScholarRAG, fake_llm: FakeLLM
) -> None:
    valid = _by_title(service)["Example RAG Paper"]
    with pytest.raises(KeyError, match="nope"):
        service.summarize([valid, "nope"])
    assert fake_llm.calls == []


def test_service_summarize_paper_without_chunks_raises_before_any_llm_call(
    service: ScholarRAG, fake_llm: FakeLLM
) -> None:
    valid = _by_title(service)["Example RAG Paper"]
    empty = _add_empty_doc(service)
    with pytest.raises(NoTextError, match="scan1"):
        service.summarize([valid, empty])
    assert fake_llm.calls == []


def test_service_summarize_check_false_leaves_faithfulness_none(service: ScholarRAG) -> None:
    rag = _by_title(service)["Example RAG Paper"]
    resp = service.summarize([rag], check=False).papers[0].response
    assert resp.faithfulness is None


def test_service_summarize_check_true_scores_faithfulness(service: ScholarRAG) -> None:
    rag = _by_title(service)["Example RAG Paper"]
    resp = service.summarize([rag], check=True).papers[0].response
    assert resp.faithfulness == 1.0


def test_service_summarize_out_of_range_marker_is_invalid_citation(
    service: ScholarRAG, fake_llm: FakeLLM
) -> None:
    fake_llm.responder = lambda system, user: "The paper studies retrieval [99]."
    rag = _by_title(service)["GNN Molecules"]
    resp = service.summarize([rag], check=False).papers[0].response
    assert resp.invalid_citations == [99]
    assert resp.citations == []


def test_service_summarize_refusal_answer_sets_refused(
    service: ScholarRAG, fake_llm: FakeLLM
) -> None:
    fake_llm.responder = lambda system, user: REFUSAL
    rag = _by_title(service)["GNN Molecules"]
    resp = service.summarize([rag]).papers[0].response
    assert resp.refused is True
    assert resp.citations == []


def test_service_summarize_does_not_load_retriever_or_index(
    make_service: Callable[..., ScholarRAG], service: ScholarRAG
) -> None:
    fresh = make_service()  # same db as `service`, which already ingested the corpus
    ids = list(_by_title(fresh).values())
    assert len(fresh.summarize(ids).papers) == 3
    assert fresh._retriever is None
    assert fresh._index is None


# API ---------------------------------------------------------------------------------------
@pytest.fixture
def client(service: ScholarRAG, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> TestClient:
    monkeypatch.chdir(tmp_path)
    return TestClient(create_app(service), headers={CSRF_HEADER: "1"})


def test_api_summarize_happy_path(client: TestClient, service: ScholarRAG) -> None:
    ids = _by_title(service)
    a, b = ids["Example RAG Paper"], ids["GNN Molecules"]
    r = client.post("/summarize", json={"doc_ids": [a, b], "passages": 3})
    assert r.status_code == 200
    papers = r.json()["papers"]
    assert [p["doc_id"] for p in papers] == [a, b]
    assert [p["title"] for p in papers] == ["Example RAG Paper", "GNN Molecules"]
    for p in papers:
        assert p["passages_read"] <= 3
        assert {c["doc_id"] for c in p["response"]["retrieved_chunks"]} == {p["doc_id"]}


def test_api_summarize_unknown_id_is_404(client: TestClient, service: ScholarRAG) -> None:
    r = client.post("/summarize", json={"doc_ids": ["missing"]})
    assert r.status_code == 404
    assert "missing" in r.json()["detail"]


@pytest.mark.parametrize(
    "body",
    [
        {"doc_ids": []},
        {"doc_ids": [f"d{i}" for i in range(11)]},
        {"doc_ids": ["x"], "passages": 0},
        {"doc_ids": ["x"], "passages": 51},
    ],
    ids=["empty-list", "eleven-ids", "zero-passages", "too-many-passages"],
)
def test_api_summarize_invalid_body_is_422(client: TestClient, body: dict[str, object]) -> None:
    assert client.post("/summarize", json=body).status_code == 422


def test_api_summarize_paper_without_text_is_422(
    client: TestClient, service: ScholarRAG
) -> None:
    empty = _add_empty_doc(service)
    r = client.post("/summarize", json={"doc_ids": [empty]})
    assert r.status_code == 422
    assert "no searchable text" in r.json()["detail"]


def test_api_summarize_llm_error_is_503(
    client: TestClient, service: ScholarRAG, fake_llm: FakeLLM
) -> None:
    def broken(system: str, user: str) -> str:
        raise LLMError("cannot reach Ollama")

    fake_llm.responder = broken
    r = client.post("/summarize", json={"doc_ids": [_by_title(service)["GNN Molecules"]]})
    assert r.status_code == 503
    assert "Ollama" in r.json()["detail"]


def test_api_summarize_without_csrf_header_is_403(
    service: ScholarRAG, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.chdir(tmp_path)
    bare = TestClient(create_app(service))
    r = bare.post("/summarize", json={"doc_ids": [_by_title(service)["GNN Molecules"]]})
    assert r.status_code == 403


# CLI ---------------------------------------------------------------------------------------
@pytest.fixture
def cli_service(service: ScholarRAG, monkeypatch: pytest.MonkeyPatch) -> ScholarRAG:
    """The CLI builds its own ScholarRAG (real LLM); hand it the fake-LLM one instead."""
    monkeypatch.setattr("scholarrag.cli.ScholarRAG", lambda settings: service)
    return service


def test_cli_summarize_by_id(cli_service: ScholarRAG) -> None:
    gnn = _by_title(cli_service)["GNN Molecules"]
    r = CliRunner().invoke(cli_app, ["summarize", gnn])
    assert r.exit_code == 0, r.output
    assert f"GNN Molecules  ({gnn})" in r.output
    assert "Read 1 of 1 passages" in r.output
    assert "Sources:" in r.output


def test_cli_summarize_by_tag(cli_service: ScholarRAG) -> None:
    ids = _by_title(cli_service)
    cli_service.registry.update_document(ids["GNN Molecules"], tags=["demo"])
    r = CliRunner().invoke(cli_app, ["summarize", "--tag", "demo", "--json"])
    assert r.exit_code == 0, r.output
    assert [p["doc_id"] for p in json.loads(r.output)["papers"]] == [ids["GNN Molecules"]]


def test_cli_summarize_without_id_or_tag_exits_1(cli_service: ScholarRAG,
                                                 fake_llm: FakeLLM) -> None:
    r = CliRunner().invoke(cli_app, ["summarize"])
    assert r.exit_code == 1
    assert "at least one document ID or --tag" in r.output
    assert fake_llm.calls == []


def test_cli_summarize_unknown_tag_exits_1(cli_service: ScholarRAG) -> None:
    r = CliRunner().invoke(cli_app, ["summarize", "--tag", "nonexistent"])
    assert r.exit_code == 1
    assert "nonexistent" in r.output


def test_cli_summarize_unknown_id_exits_1(cli_service: ScholarRAG) -> None:
    r = CliRunner().invoke(cli_app, ["summarize", "nope"])
    assert r.exit_code == 1
    assert "no document nope" in r.output


def test_cli_summarize_json_is_valid_json(cli_service: ScholarRAG) -> None:
    ids = _by_title(cli_service)
    r = CliRunner().invoke(cli_app, ["summarize", ids["GNN Molecules"], "--json"])
    assert r.exit_code == 0, r.output
    papers = json.loads(r.output)["papers"]
    assert len(papers) == 1
    assert papers[0]["title"] == "GNN Molecules"
    assert papers[0]["response"]["answer"]
