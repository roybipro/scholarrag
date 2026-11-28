from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path

import pytest

from scholarrag.config import Settings, load_settings
from scholarrag.generation.faithfulness import JUDGE_SYSTEM
from scholarrag.generation.llm import FakeLLM
from scholarrag.retrieval.embedder import HashEmbedder
from scholarrag.service import ScholarRAG


@pytest.fixture(autouse=True)
def _ignore_user_dotenv(monkeypatch: pytest.MonkeyPatch) -> None:
    """A developer's own .env (API keys, provider choice) must not change test behaviour."""
    monkeypatch.setenv("SCHOLARRAG_NO_DOTENV", "1")


def _esc(s: str) -> str:
    return s.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")


def make_pdf(path: Path, pages: list[str], title: str | None = None) -> Path:
    """Write a minimal valid PDF with one text stream per page (Helvetica, no deps)."""
    objs: list[bytes] = []
    n_pages = len(pages)
    page_ids = [4 + 2 * i for i in range(n_pages)]
    objs.append(b"<< /Type /Catalog /Pages 2 0 R >>")
    kids = " ".join(f"{pid} 0 R" for pid in page_ids)
    objs.append(f"<< /Type /Pages /Kids [{kids}] /Count {n_pages} >>".encode())
    objs.append(b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>")
    for i, text in enumerate(pages):
        ops = ["BT", "/F1 11 Tf", "14 TL", "50 750 Td"]
        for line in text.split("\n"):
            ops.append(f"({_esc(line)}) Tj T*")
        ops.append("ET")
        stream = "\n".join(ops).encode("latin-1")
        objs.append(
            f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
            f"/Resources << /Font << /F1 3 0 R >> >> /Contents {page_ids[i] + 1} 0 R >>".encode()
        )
        objs.append(
            f"<< /Length {len(stream)} >>\nstream\n".encode() + stream + b"\nendstream"
        )
    info_id = None
    if title:
        objs.append(f"<< /Title ({_esc(title)}) /CreationDate (D:20230415120000Z) >>".encode())
        info_id = len(objs)

    out = bytearray(b"%PDF-1.4\n")
    offsets = []
    for num, body in enumerate(objs, start=1):
        offsets.append(len(out))
        out += f"{num} 0 obj\n".encode() + body + b"\nendobj\n"
    xref = len(out)
    out += f"xref\n0 {len(objs) + 1}\n0000000000 65535 f \n".encode()
    for off in offsets:
        out += f"{off:010d} 00000 n \n".encode()
    trailer = f"<< /Size {len(objs) + 1} /Root 1 0 R"
    if info_id:
        trailer += f" /Info {info_id} 0 R"
    out += f"trailer\n{trailer} >>\nstartxref\n{xref}\n%%EOF\n".encode()
    path.write_bytes(bytes(out))
    return path


RAG_PAGES = [
    "Retrieval Augmented Generation for Grounded Answers\n"
    "Abstract. Dense retrieval reduces hallucination when grounding is enforced.\n"
    "We retrieve passages with a bi-encoder and condition the generator on them.",
    "Results. On the benchmark, grounded generation improved faithfulness to 0.91.\n"
    "Citations were checked by human annotators on a sample of answers.",
]
HYBRID_PAGES = [
    "Hybrid Sparse and Dense Retrieval Study\n"
    "We combine BM25 keyword search with dense embeddings using reciprocal rank fusion.",
    "Hybrid search improved recall at five from 0.72 to 0.84 on scientific questions.",
]
GNN_PAGES = [
    "Graph Neural Networks for Molecules\n"
    "Message passing networks predict molecular properties from atom graphs.\n"
    "The model uses edge features and attention over neighbouring atoms.",
]


@pytest.fixture
def corpus(tmp_path: Path) -> Path:
    raw = tmp_path / "raw"
    raw.mkdir()
    make_pdf(raw / "rag.pdf", RAG_PAGES, title="Example RAG Paper")
    make_pdf(raw / "hybrid.pdf", HYBRID_PAGES)
    make_pdf(raw / "gnn.pdf", GNN_PAGES, title="GNN Molecules")
    return raw


@pytest.fixture
def settings(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Settings:
    monkeypatch.setenv("SCHOLARRAG_CONFIG", str(tmp_path / "missing.yaml"))
    return load_settings(
        overrides={
            "paths": {
                "data_dir": str(tmp_path / "data"),
                "raw_dir": str(tmp_path / "data/raw"),
                "db_path": str(tmp_path / "data/test.db"),
                "index_dir": str(tmp_path / "data/indexes"),
                "runs_dir": str(tmp_path / "runs"),
            },
            "embedding": {"provider": "hash"},
            "chunking": {"size": 200, "overlap": 40},
            "llm": {"provider": "fake"},
        }
    )


def default_responder(system: str, user: str) -> str:
    if system == JUDGE_SYSTEM:
        if "fabricated" in user:
            return json.dumps({"label": "unsupported", "rationale": "not in passage"})
        return json.dumps({"label": "supported", "rationale": "stated directly"})
    if "pizza" in user.lower():
        return "I cannot find this in the provided papers."
    return "Dense retrieval reduces hallucination when grounding is enforced [1]."


@pytest.fixture
def fake_llm() -> FakeLLM:
    return FakeLLM(default_responder)


@pytest.fixture
def make_service(settings: Settings, fake_llm: FakeLLM) -> Callable[..., ScholarRAG]:
    def _make(**overrides: object) -> ScholarRAG:
        s = settings
        if overrides:
            s = Settings.model_validate({**settings.model_dump(), **overrides})
        return ScholarRAG(s, embedder=HashEmbedder(), llm=fake_llm)

    return _make


@pytest.fixture
def service(make_service: Callable[..., ScholarRAG], corpus: Path) -> ScholarRAG:
    svc = make_service()
    svc.ingest(corpus)
    return svc
