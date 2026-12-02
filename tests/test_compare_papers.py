"""Paper comparison: `ScholarRAG.compare` and `POST /compare`."""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from scholarrag.api.app import CSRF_HEADER, create_app
from scholarrag.generation.llm import FakeLLM, LLMError
from scholarrag.service import COMPARE_QUESTION, ScholarRAG


@pytest.fixture
def client(service: ScholarRAG, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> TestClient:
    monkeypatch.chdir(tmp_path)
    return TestClient(create_app(service), headers={CSRF_HEADER: "1"})


def _ids(service: ScholarRAG) -> dict[str, str]:
    return {d.title: d.id for d in service.registry.list_documents()}


def test_compare_returns_one_paper_per_doc_in_request_order(service: ScholarRAG) -> None:
    ids = _ids(service)
    order = [ids["GNN Molecules"], ids["Example RAG Paper"]]
    result = service.compare(order, "dataset")
    assert [p.doc_id for p in result.papers] == order
    assert [p.title for p in result.papers] == ["GNN Molecules", "Example RAG Paper"]
    assert result.dimension == "dataset"


def test_compare_each_paper_only_retrieves_and_cites_itself(service: ScholarRAG) -> None:
    ids = list(_ids(service).values())
    result = service.compare(ids, "retrieval")
    assert len(result.papers) == 3
    for paper in result.papers:
        chunks = paper.response.retrieved_chunks
        assert chunks
        assert {c.doc_id for c in chunks} == {paper.doc_id}
        assert {c.doc_id for c in paper.response.citations} <= {paper.doc_id}


def test_compare_duplicate_ids_collapse_keeping_first_order(service: ScholarRAG) -> None:
    ids = _ids(service)
    a, b = ids["Example RAG Paper"], ids["GNN Molecules"]
    result = service.compare([a, b, a, b, a], "dataset")
    assert [p.doc_id for p in result.papers] == [a, b]


def test_compare_unknown_id_raises_key_error(service: ScholarRAG) -> None:
    a = _ids(service)["Example RAG Paper"]
    with pytest.raises(KeyError, match="nope"):
        service.compare([a, "nope"], "dataset")


def test_compare_question_contains_stripped_dimension(
    service: ScholarRAG, fake_llm: FakeLLM
) -> None:
    ids = list(_ids(service).values())[:2]
    result = service.compare(ids, "  evaluation metric ")
    expected = COMPARE_QUESTION.format(dimension="evaluation metric")
    assert result.question == expected
    assert result.dimension == "evaluation metric"
    assert "evaluation metric" in result.papers[0].response.question
    assert any(expected in user for _, user in fake_llm.calls)


def test_api_compare_happy_path(client: TestClient, service: ScholarRAG) -> None:
    ids = _ids(service)
    a, b = ids["Example RAG Paper"], ids["GNN Molecules"]
    r = client.post("/compare", json={"doc_ids": [a, b], "dimension": "dataset"})
    assert r.status_code == 200
    body = r.json()
    assert body["dimension"] == "dataset"
    assert "dataset" in body["question"]
    assert [p["doc_id"] for p in body["papers"]] == [a, b]
    assert [p["title"] for p in body["papers"]] == ["Example RAG Paper", "GNN Molecules"]
    for p in body["papers"]:
        assert {c["doc_id"] for c in p["response"]["retrieved_chunks"]} == {p["doc_id"]}


def test_api_compare_one_doc_is_422(client: TestClient, service: ScholarRAG) -> None:
    a = next(iter(_ids(service).values()))
    r = client.post("/compare", json={"doc_ids": [a], "dimension": "dataset"})
    assert r.status_code == 422


def test_api_compare_same_doc_twice_is_422(client: TestClient, service: ScholarRAG) -> None:
    a = next(iter(_ids(service).values()))
    r = client.post("/compare", json={"doc_ids": [a, a], "dimension": "dataset"})
    assert r.status_code == 422


@pytest.mark.parametrize("dimension", ["", "   ", "\t\n"])
def test_api_compare_blank_dimension_is_422(
    client: TestClient, service: ScholarRAG, dimension: str
) -> None:
    a, b = list(_ids(service).values())[:2]
    r = client.post("/compare", json={"doc_ids": [a, b], "dimension": dimension})
    assert r.status_code == 422


def test_api_compare_more_than_ten_docs_is_422(client: TestClient) -> None:
    r = client.post("/compare", json={"doc_ids": [f"d{i}" for i in range(11)],
                                      "dimension": "dataset"})
    assert r.status_code == 422


def test_api_compare_unknown_doc_is_404(client: TestClient, service: ScholarRAG) -> None:
    a = next(iter(_ids(service).values()))
    r = client.post("/compare", json={"doc_ids": [a, "missing"], "dimension": "dataset"})
    assert r.status_code == 404
    assert "missing" in r.json()["detail"]


def test_api_compare_llm_error_is_503(
    client: TestClient, service: ScholarRAG, fake_llm: FakeLLM
) -> None:
    def broken(system: str, user: str) -> str:
        raise LLMError("cannot reach Ollama")

    fake_llm.responder = broken
    a, b = list(_ids(service).values())[:2]
    r = client.post("/compare", json={"doc_ids": [a, b], "dimension": "dataset"})
    assert r.status_code == 503
    assert "Ollama" in r.json()["detail"]
