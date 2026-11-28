"""FastAPI app (FR-34, PRD section 9)."""

from __future__ import annotations

import hashlib
import re
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.concurrency import run_in_threadpool
from pydantic import BaseModel, Field

from scholarrag import __version__
from scholarrag.config import load_settings
from scholarrag.evaluation.runner import load_run
from scholarrag.generation.llm import LLMError
from scholarrag.logs import setup_logging
from scholarrag.models import DocumentInfo, Filters, QueryResponse
from scholarrag.retrieval.index import IndexMismatchError
from scholarrag.service import ScholarRAG

MAX_UPLOAD_BYTES = 100 * 1024 * 1024
_SAFE_NAME = re.compile(r"[^A-Za-z0-9._-]+")


class QueryRequest(BaseModel):
    question: str = Field(min_length=1)
    filters: Filters | None = None
    top_k: int | None = Field(default=None, gt=0, le=50)
    check: bool | None = None


class UploadResult(BaseModel):
    status: str
    document: DocumentInfo | None = None
    error: str | None = None


class EvalRequest(BaseModel):
    gold_path: str = "gold/questions.jsonl"
    generate: bool = False
    name: str | None = None


def create_app(service: ScholarRAG | None = None) -> FastAPI:
    setup_logging("INFO")
    svc = service or ScholarRAG(load_settings())
    app = FastAPI(title="ScholarRAG", version=__version__)

    @app.get("/health")
    def health() -> dict[str, Any]:
        return {"status": "ok", "version": __version__}

    @app.get("/documents", response_model=list[DocumentInfo])
    def list_documents() -> list[DocumentInfo]:
        return svc.registry.list_documents()

    @app.post("/documents", response_model=UploadResult, status_code=201)
    async def upload(file: UploadFile = File(...)) -> UploadResult:  # noqa: B008
        name = file.filename or "upload.pdf"
        if not name.lower().endswith(".pdf"):
            raise HTTPException(415, "only PDF files are supported in v1")
        data = await file.read(MAX_UPLOAD_BYTES + 1)
        if len(data) > MAX_UPLOAD_BYTES:
            raise HTTPException(413, "file too large")
        digest = hashlib.sha256(data).hexdigest()
        if svc.registry.has_hash(digest):
            return UploadResult(status="duplicate")
        raw_dir = svc.settings.paths.raw_dir
        raw_dir.mkdir(parents=True, exist_ok=True)
        target = raw_dir / f"{digest[:8]}_{_SAFE_NAME.sub('_', Path(name).name)[-120:]}"
        target.write_bytes(data)
        report = await run_in_threadpool(svc.ingest, paths=[target])
        if report.failed:
            target.unlink(missing_ok=True)
            return UploadResult(status="failed", error=next(iter(report.failed.values())))
        doc = report.added[0] if report.added else None
        return UploadResult(status=doc.status if doc else "duplicate", document=doc)

    @app.delete("/documents/{doc_id}")
    def delete_document(doc_id: str) -> dict[str, Any]:
        if not svc.delete_document(doc_id):
            raise HTTPException(404, f"no document {doc_id}")
        return {"deleted": doc_id}

    @app.post("/index/rebuild")
    def rebuild() -> dict[str, Any]:
        return {"chunks": svc.rebuild_index()}

    @app.post("/query", response_model=QueryResponse)
    def query(req: QueryRequest) -> QueryResponse:
        try:
            return svc.ask(req.question, top_k=req.top_k, filters=req.filters, check=req.check)
        except LLMError as exc:
            raise HTTPException(503, str(exc)) from exc
        except IndexMismatchError as exc:
            raise HTTPException(409, str(exc)) from exc

    @app.post("/compare")
    def compare() -> None:
        raise HTTPException(501, "compare is planned for M5 (P1)")

    @app.post("/eval/run")
    def eval_run(req: EvalRequest) -> dict[str, Any]:
        gold = Path(req.gold_path).resolve()
        if not gold.is_relative_to(Path.cwd().resolve()) or not gold.is_file():
            raise HTTPException(404, f"gold set not found in project: {req.gold_path}")
        try:
            run_dir, metrics = svc.evaluate(gold, generate=req.generate, run_name=req.name)
        except LLMError as exc:
            raise HTTPException(503, str(exc)) from exc
        return {"run_id": run_dir.name, "metrics": metrics}

    @app.get("/eval/runs/{run_id}")
    def eval_get(run_id: str) -> dict[str, Any]:
        run = load_run(svc.settings.paths.runs_dir, run_id)
        if run is None:
            raise HTTPException(404, f"no run {run_id}")
        return run

    return app
