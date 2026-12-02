"""Streaming answers (FR-22) and the API endpoints the web UI uses (FR-35)."""

from __future__ import annotations

import json
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from scholarrag.api.app import CSRF_HEADER, create_app
from scholarrag.config import LLMConfig, with_overrides
from scholarrag.generation.llm import AnthropicClient, FakeLLM, LLMError, OllamaClient
from scholarrag.service import ScholarRAG


def parse_sse(body: str) -> list[tuple[str, dict[str, Any]]]:
    events = []
    for block in body.strip().split("\n\n"):
        lines = dict(line.split(": ", 1) for line in block.splitlines())
        events.append((lines["event"], json.loads(lines["data"])))
    return events


# answerer ------------------------------------------------------------------------
def test_stream_matches_non_streaming_answer(service: ScholarRAG) -> None:
    q = "Does dense retrieval reduce hallucination?"
    events = list(service.ask_stream(q))
    names = [n for n, _ in events]
    assert names[0] == "retrieved" and names[-1] == "done" and "checking" in names
    assert names.count("token") > 3
    tokens = "".join(d["text"] for n, d in events if n == "token")
    done = events[-1][1]
    plain = service.ask(q).model_dump()
    assert tokens.strip() == done["answer"] == plain["answer"]
    assert done["claims"] == plain["claims"] and done["faithfulness"] == 1.0
    assert [c["chunk_id"] for c in events[0][1]["chunks"]] == [
        c["chunk_id"] for c in done["retrieved_chunks"]
    ]
    assert "generate" in done["latency_ms"] and "check" in done["latency_ms"]


def test_stream_refusals(service: ScholarRAG) -> None:
    events = list(service.ask_stream("best pizza dough?"))  # the LLM refuses
    assert "checking" not in [n for n, _ in events] and events[-1][1]["refused"]
    strict = ScholarRAG(with_overrides(service.settings, {"retrieval": {"min_score": 0.99}}),
                        embedder=service.embedder, llm=service.llm)
    events = list(strict.ask_stream("anything at all"))
    assert [n for n, _ in events] == ["retrieved", "done"]  # threshold: no LLM call
    assert events[-1][1]["refused"]
    no_check = [n for n, _ in service.ask_stream("dense retrieval", check=False)]
    assert "checking" not in no_check


def test_fake_llm_stream_concatenates() -> None:
    llm = FakeLLM(lambda s, u: "One two  three [1].")
    assert list(llm.stream("s", "u")) == ["One ", "two  ", "three ", "[1]."]


# provider streaming, with httpx.stream faked -----------------------------------
class _FakeResponse:
    def __init__(self, status: int, lines: list[str]) -> None:
        self.status_code = status
        self._lines = lines
        self.text = "\n".join(lines)

    def read(self) -> bytes:
        return self.text.encode()

    def iter_lines(self) -> Iterator[str]:
        yield from self._lines


def _fake_stream(monkeypatch: pytest.MonkeyPatch, status: int, lines: list[str],
                 seen: dict[str, Any]) -> None:
    @contextmanager
    def fake(method: str, url: str, **kw: Any) -> Iterator[_FakeResponse]:
        seen.update(url=url, **kw)
        yield _FakeResponse(status, lines)

    monkeypatch.setattr("scholarrag.generation.llm.httpx.stream", fake)


def test_ollama_stream(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: dict[str, Any] = {}
    lines = [json.dumps({"message": {"content": t}, "done": False}) for t in ("Hi", " there")]
    lines += ["", json.dumps({"message": {"content": ""}, "done": True}), "ignored"]
    _fake_stream(monkeypatch, 200, lines, seen)
    client = OllamaClient(LLMConfig(model="m"))
    assert list(client.stream("sys", "user")) == ["Hi", " there"]
    assert seen["json"]["stream"] is True and seen["url"].endswith("/api/chat")

    _fake_stream(monkeypatch, 200, [json.dumps({"error": "model not found"})], seen)
    with pytest.raises(LLMError, match="model not found"):
        list(client.stream("s", "u"))
    _fake_stream(monkeypatch, 500, ["boom"], seen)
    with pytest.raises(LLMError, match="500"):
        list(client.stream("s", "u"))


def test_transport_errors_become_llm_errors(monkeypatch: pytest.MonkeyPatch) -> None:
    import httpx

    def timeout(*a: Any, **kw: Any) -> Any:
        raise httpx.ConnectTimeout("timed out")

    monkeypatch.setattr("scholarrag.generation.llm.httpx.stream", timeout)
    monkeypatch.setattr("scholarrag.generation.llm.httpx.post", timeout)
    client = OllamaClient(LLMConfig(model="m"))
    with pytest.raises(LLMError, match="timed out"):
        list(client.stream("s", "u"))
    with pytest.raises(LLMError, match="timed out"):
        client.complete("s", "u")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "k")
    anthropic = AnthropicClient(LLMConfig(provider="anthropic", model="x"))
    with pytest.raises(LLMError, match="Anthropic API"):
        list(anthropic.stream("s", "u"))
    with pytest.raises(LLMError, match="Anthropic API"):
        anthropic.complete("s", "u")


def test_anthropic_stream(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
    seen: dict[str, Any] = {}
    ev = [
        {"type": "message_start"},
        {"type": "content_block_delta", "delta": {"type": "text_delta", "text": "Grounded"}},
        {"type": "ping"},
        {"type": "content_block_delta", "delta": {"type": "text_delta", "text": " [1]."}},
        {"type": "message_stop"},
    ]
    lines = []
    for e in ev:
        lines += [f"event: {e['type']}", f"data: {json.dumps(e)}", ""]
    _fake_stream(monkeypatch, 200, lines, seen)
    client = AnthropicClient(LLMConfig(provider="anthropic", model="claude-sonnet-5-5"))
    assert "".join(client.stream("sys", "user")) == "Grounded [1]."
    assert seen["json"]["stream"] is True and seen["headers"]["x-api-key"] == "test-key"

    err = {"type": "error", "error": {"message": "overloaded"}}
    _fake_stream(monkeypatch, 200, [f"data: {json.dumps(err)}"], seen)
    with pytest.raises(LLMError, match="overloaded"):
        list(client.stream("s", "u"))


# API -----------------------------------------------------------------------------
@pytest.fixture
def client(service: ScholarRAG, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> TestClient:
    monkeypatch.chdir(tmp_path)
    return TestClient(create_app(service), headers={CSRF_HEADER: "1"})


def test_query_stream_endpoint(client: TestClient) -> None:
    r = client.post("/query/stream", json={"question": "Does dense retrieval help?"})
    assert r.status_code == 200 and r.headers["content-type"].startswith("text/event-stream")
    events = parse_sse(r.text)
    assert events[0][0] == "retrieved" and events[-1][0] == "done"
    assert events[-1][1]["citations"][0]["index"] == 1
    assert client.post("/query/stream", json={"question": ""}).status_code == 422


def test_query_stream_reports_errors(service: ScholarRAG, client: TestClient,
                                     fake_llm: FakeLLM) -> None:
    def broken(system: str, user: str) -> str:
        raise LLMError("cannot reach Ollama")

    fake_llm.responder = broken
    events = parse_sse(client.post("/query/stream", json={"question": "dense"}).text)
    assert [n for n, _ in events] == ["retrieved", "error"]
    assert "Ollama" in events[-1][1]["message"]

    def crash(system: str, user: str) -> str:
        raise RuntimeError("secret internal detail")

    fake_llm.responder = crash
    events = parse_sse(client.post("/query/stream", json={"question": "dense"}).text)
    assert events[-1] == ("error", {"message": "internal error while answering"})


def test_chunk_context_endpoint(service: ScholarRAG, client: TestClient) -> None:
    doc = next(d for d in service.registry.list_documents() if d.title == "Example RAG Paper")
    chunks = service.registry.chunks_for(doc.id)
    assert len(chunks) >= 2
    r = client.get(f"/chunks/{chunks[1].id}")
    assert r.status_code == 200
    body = r.json()
    assert body["chunk"]["id"] == chunks[1].id and body["document"]["id"] == doc.id
    assert [c["id"] for c in body["before"]] == [chunks[0].id]
    assert client.get(f"/chunks/{chunks[0].id}?context=0").json()["after"] == []
    assert client.get("/chunks/nope").status_code == 404
    assert client.get(f"/chunks/{chunks[0].id}?context=99").status_code == 422


def test_document_detail_edit_and_pdf(service: ScholarRAG, client: TestClient,
                                      corpus: Path) -> None:
    doc = next(d for d in service.registry.list_documents() if d.title == "GNN Molecules")
    assert client.get(f"/documents/{doc.id}").json()["title"] == "GNN Molecules"
    r = client.patch(f"/documents/{doc.id}", json={"year": 2021, "tags": [" gnn ", "gnn", ""]})
    assert r.status_code == 200 and r.json()["year"] == 2021 and r.json()["tags"] == ["gnn"]
    assert r.json()["title"] == "GNN Molecules"  # untouched fields stay
    assert client.patch(f"/documents/{doc.id}", json={"title": ""}).status_code == 422
    assert client.patch("/documents/nope", json={"year": 2020}).status_code == 404

    pdf = client.get(f"/documents/{doc.id}/pdf")
    assert pdf.status_code == 200 and pdf.headers["content-type"] == "application/pdf"
    assert pdf.headers["content-disposition"].startswith("inline")
    assert pdf.content.startswith(b"%PDF")
    (corpus / "gnn.pdf").unlink()
    assert client.get(f"/documents/{doc.id}/pdf").status_code == 410
    assert client.get("/documents/nope/pdf").status_code == 404


def test_cors_allows_only_configured_origins(client: TestClient) -> None:
    pre = {"Access-Control-Request-Method": "POST",
           "Access-Control-Request-Headers": "content-type"}
    ok = client.options("/query/stream", headers={"Origin": "http://localhost:3000", **pre})
    assert ok.headers.get("access-control-allow-origin") == "http://localhost:3000"
    bad = client.options("/query/stream", headers={"Origin": "https://evil.example", **pre})
    assert "access-control-allow-origin" not in bad.headers
