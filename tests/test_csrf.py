"""CsrfGuard: state-changing requests need the client header and an allowed Origin."""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from scholarrag.api.app import CSRF_HEADER, create_app
from scholarrag.service import ScholarRAG
from tests.conftest import GNN_PAGES, make_pdf

GOOD = "http://localhost:3000"
EVIL = "http://evil.example"
HDR = {CSRF_HEADER: "1"}


@pytest.fixture
def client(service: ScholarRAG, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> TestClient:
    monkeypatch.chdir(tmp_path)
    return TestClient(create_app(service))  # no default headers


def _doc_id(service: ScholarRAG) -> str:
    return service.registry.list_documents()[0].id


def _pdf(tmp_path: Path) -> bytes:
    return make_pdf(tmp_path / "up.pdf", [GNN_PAGES[0] + "\nCsrf unique sentence."]).read_bytes()


def _send(client: TestClient, kind: str, doc_id: str, tmp_path: Path,
          headers: dict[str, str]) -> int:
    if kind == "query":
        r = client.post("/query", json={"question": "dense retrieval"}, headers=headers)
    elif kind == "patch":
        r = client.patch(f"/documents/{doc_id}", json={"title": "Changed"}, headers=headers)
    elif kind == "delete":
        r = client.delete(f"/documents/{doc_id}", headers=headers)
    else:
        r = client.post("/documents", files={"file": ("n.pdf", _pdf(tmp_path))}, headers=headers)
    return r.status_code


KINDS = ["query", "patch", "delete", "upload"]


@pytest.mark.parametrize("kind", KINDS)
def test_unsafe_request_without_header_is_forbidden(
    client: TestClient, service: ScholarRAG, tmp_path: Path, kind: str
) -> None:
    before = {d.id: d.title for d in service.registry.list_documents()}
    assert _send(client, kind, _doc_id(service), tmp_path, {}) == 403
    assert {d.id: d.title for d in service.registry.list_documents()} == before


def test_rejected_delete_leaves_document(client: TestClient, service: ScholarRAG) -> None:
    doc_id = _doc_id(service)
    r = client.delete(f"/documents/{doc_id}")
    assert r.status_code == 403
    assert r.json()["detail"].startswith("Forbidden: ")
    assert client.get(f"/documents/{doc_id}").status_code == 200


@pytest.mark.parametrize("kind", KINDS)
def test_unsafe_request_with_header_and_no_origin_passes(
    client: TestClient, service: ScholarRAG, tmp_path: Path, kind: str
) -> None:
    expected = {"query": 200, "patch": 200, "delete": 200, "upload": 201}[kind]
    assert _send(client, kind, _doc_id(service), tmp_path, HDR) == expected


def test_foreign_origin_with_header_is_forbidden(client: TestClient, service: ScholarRAG) -> None:
    doc_id = _doc_id(service)
    r = client.delete(f"/documents/{doc_id}", headers={**HDR, "Origin": EVIL})
    assert r.status_code == 403
    assert r.json()["detail"].startswith("Forbidden: ")
    assert client.get(f"/documents/{doc_id}").status_code == 200


@pytest.mark.parametrize("origin", [GOOD, GOOD + "/"])
def test_allowed_origin_with_header_passes(client: TestClient, origin: str) -> None:
    r = client.post("/query", json={"question": "dense retrieval"},
                    headers={**HDR, "Origin": origin})
    assert r.status_code == 200


@pytest.mark.parametrize("path", ["/documents", "/health"])
def test_reads_are_not_guarded(client: TestClient, path: str) -> None:
    assert client.get(path).status_code == 200
    assert client.get(path, headers={"Origin": EVIL}).status_code == 200


def test_preflight_from_allowed_origin_lists_client_header(
    client: TestClient, service: ScholarRAG
) -> None:
    r = client.options(f"/documents/{_doc_id(service)}", headers={
        "Origin": GOOD,
        "Access-Control-Request-Method": "DELETE",
        "Access-Control-Request-Headers": CSRF_HEADER,
    })
    assert r.status_code == 200
    assert r.headers["access-control-allow-origin"] == GOOD
    assert CSRF_HEADER in r.headers["access-control-allow-headers"].lower()


def test_preflight_from_foreign_origin_gets_no_allow_origin(
    client: TestClient, service: ScholarRAG
) -> None:
    r = client.options(f"/documents/{_doc_id(service)}", headers={
        "Origin": EVIL,
        "Access-Control-Request-Method": "DELETE",
        "Access-Control-Request-Headers": CSRF_HEADER,
    })
    assert "access-control-allow-origin" not in r.headers


def test_forbidden_response_still_has_cors_headers(client: TestClient) -> None:
    r = client.post("/query", json={"question": "x"}, headers={"Origin": GOOD})
    assert r.status_code == 403
    assert r.headers["access-control-allow-origin"] == GOOD


def test_query_stream_with_header_streams_events(client: TestClient) -> None:
    r = client.post("/query/stream", json={"question": "dense retrieval"}, headers=HDR)
    assert r.status_code == 200
    assert r.headers["content-type"].startswith("text/event-stream")
    assert "event: retrieved" in r.text and "event: done" in r.text


def test_query_stream_without_header_is_forbidden(client: TestClient) -> None:
    assert client.post("/query/stream", json={"question": "x"}).status_code == 403
