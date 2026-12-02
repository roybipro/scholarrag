"""Config, API and CLI."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from typer.testing import CliRunner

from scholarrag.api.app import CSRF_HEADER, create_app
from scholarrag.cli import app as cli_app
from scholarrag.config import load_settings
from scholarrag.service import ScholarRAG
from tests.conftest import GNN_PAGES, make_pdf


# config ------------------------------------------------------------------
def test_yaml_env_and_override_precedence(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cfg = tmp_path / "c.yaml"
    cfg.write_text("retrieval:\n  top_k: 7\n  mode: hybrid\nllm:\n  model: tiny\n")
    monkeypatch.setenv("SCHOLARRAG_LLM__MODEL", "from-env")
    s = load_settings(cfg)
    assert s.retrieval.top_k == 7 and s.retrieval.mode == "hybrid"
    assert s.llm.model == "from-env"  # env beats yaml
    s2 = load_settings(cfg, {"retrieval": {"top_k": 3}})
    assert s2.retrieval.top_k == 3 and s2.retrieval.mode == "hybrid"  # siblings kept


def test_repo_default_config_loads(monkeypatch: pytest.MonkeyPatch) -> None:
    root = Path(__file__).resolve().parents[1]
    s = load_settings(root / "configs/default.yaml")
    assert s.chunking.size == 800 and s.chunking.overlap == 150
    assert s.embedding.model == "BAAI/bge-small-en-v1.5"
    assert s.llm.provider == "ollama"
    monkeypatch.delenv("SCHOLARRAG_CONFIG")


# API ---------------------------------------------------------------------
@pytest.fixture
def client(service: ScholarRAG, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> TestClient:
    monkeypatch.chdir(tmp_path)
    return TestClient(create_app(service), headers={CSRF_HEADER: "1"})


def test_api_documents_and_query(client: TestClient, tmp_path: Path) -> None:
    assert client.get("/health").json()["status"] == "ok"
    assert len(client.get("/documents").json()) == 3

    pdf = make_pdf(tmp_path / "new.pdf", [GNN_PAGES[0] + "\nExtra unique sentence about lipids."])
    with pdf.open("rb") as f:
        r = client.post("/documents", files={"file": ("new paper.pdf", f, "application/pdf")})
    assert r.status_code == 201 and r.json()["status"] == "indexed"
    doc_id = r.json()["document"]["id"]
    with pdf.open("rb") as f:
        assert client.post("/documents", files={"file": ("x.pdf", f)}).json()["status"] \
            == "duplicate"
    assert client.post("/documents", files={"file": ("x.docx", b"hi")}).status_code == 415

    q = client.post("/query", json={"question": "dense retrieval hallucination", "top_k": 3})
    body = q.json()
    assert q.status_code == 200
    assert body["citations"][0]["index"] == 1 and body["faithfulness"] == 1.0
    assert len(body["retrieved_chunks"]) == 3

    assert client.delete(f"/documents/{doc_id}").json() == {"deleted": doc_id}
    assert client.delete(f"/documents/{doc_id}").status_code == 404
    assert client.post("/index/rebuild").json()["chunks"] > 0
    assert client.post("/compare").status_code == 422  # body required; see test_compare_papers.py


def test_api_eval(client: TestClient, service: ScholarRAG, tmp_path: Path) -> None:
    doc = service.registry.list_documents()[0]
    (tmp_path / "gold.jsonl").write_text(
        json.dumps({"question": doc.title, "expected_docs": [doc.id]})
    )
    r = client.post("/eval/run", json={"gold_path": "gold.jsonl"})
    assert r.status_code == 200
    run_id = r.json()["run_id"]
    got = client.get(f"/eval/runs/{run_id}").json()
    assert got["metrics"]["n_questions"] == 1 and len(got["results"]) == 1
    assert client.get("/eval/runs/nope").status_code == 404
    assert client.post("/eval/run", json={"gold_path": "/etc/passwd"}).status_code == 404


# CLI ---------------------------------------------------------------------
def test_cli_ingest_docs_eval(corpus: Path, tmp_path: Path) -> None:
    cfg = tmp_path / "cli.yaml"
    cfg.write_text(
        f"paths:\n  db_path: {tmp_path}/cli.db\n  index_dir: {tmp_path}/idx\n"
        f"  runs_dir: {tmp_path}/runs\n"
        "embedding:\n  provider: hash\n"
        "llm:\n  base_url: http://127.0.0.1:9\n  timeout_s: 2\n"
    )
    runner = CliRunner()
    base = ["--config", str(cfg)]

    r = runner.invoke(cli_app, [*base, "ingest", str(corpus), "-t", "demo"])
    assert r.exit_code == 0, r.output
    assert '"added": 3' in r.output

    r = runner.invoke(cli_app, [*base, "docs", "--json"])
    docs = json.loads(r.output)
    assert len(docs) == 3 and docs[0]["tags"] == ["demo"]

    r = runner.invoke(cli_app, [*base, "edit", docs[0]["id"], "--year", "2020"])
    assert r.exit_code == 0 and '"year": 2020' in r.output

    gold = tmp_path / "g.jsonl"
    gold.write_text(json.dumps({"question": docs[0]["title"], "expected_docs": [docs[0]["id"]]}))
    r = runner.invoke(cli_app, [*base, "eval", str(gold), "--name", "cli"])
    assert r.exit_code == 0, r.output
    assert "recall@5" in r.output

    r = runner.invoke(cli_app, [*base, "index"])
    assert "Indexed" in r.output

    # Ollama is not running on port 9: a clear error, not a traceback.
    r = runner.invoke(cli_app, [*base, "ask", "anything"])
    assert r.exit_code == 1
    assert "cannot reach Ollama" in r.output
