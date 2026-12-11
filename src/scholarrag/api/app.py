"""FastAPI app (FR-34, PRD section 9)."""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Annotated, Any

from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from pydantic import BaseModel, Field
from starlette.datastructures import Headers
from starlette.types import ASGIApp, Receive, Scope, Send

from scholarrag import __version__
from scholarrag.config import load_settings
from scholarrag.evaluation.runner import load_run
from scholarrag.generation.llm import LLMError
from scholarrag.generation.summary import DEFAULT_PASSAGES
from scholarrag.ingest.pipeline import SUPPORTED_SUFFIXES, is_supported
from scholarrag.logs import get_logger, setup_logging
from scholarrag.models import (
    Chunk,
    CompareResponse,
    DocumentInfo,
    Filters,
    QueryResponse,
    SummaryResponse,
)
from scholarrag.retrieval.index import IndexMismatchError
from scholarrag.service import NoTextError, ScholarRAG

log = get_logger("api")
MAX_UPLOAD_BYTES = 100 * 1024 * 1024
MAX_BIB_BYTES = 5 * 1024 * 1024  # a .bib is text; anything bigger is a mistake or abuse
_SAFE_NAME = re.compile(r"[^A-Za-z0-9._-]+")


class QueryRequest(BaseModel):
    question: str = Field(min_length=1)
    filters: Filters | None = None
    top_k: int | None = Field(default=None, gt=0, le=50)
    check: bool | None = None


class CompareRequest(BaseModel):
    doc_ids: list[str] = Field(min_length=2, max_length=10)
    dimension: str = Field(min_length=1, max_length=200)  # e.g. "dataset", "evaluation metric"
    top_k: int | None = Field(default=None, gt=0, le=50)
    check: bool | None = None


class SummarizeRequest(BaseModel):
    doc_ids: list[str] = Field(min_length=1, max_length=10)
    passages: int = Field(default=DEFAULT_PASSAGES, gt=0, le=50)  # read per paper
    check: bool | None = None


class UploadResult(BaseModel):
    status: str  # indexed | no_text_layer | duplicate | failed | linked (for .bib uploads)
    document: DocumentInfo | None = None
    error: str | None = None
    bib_linked: dict[str, str] = Field(default_factory=dict)  # doc_id -> BibTeX key
    bib_unmatched: list[str] = Field(default_factory=list)
    ocr: bool = False  # True when some pages' text came from OCR (FR-5)


class DocumentUpdate(BaseModel):
    title: str | None = Field(default=None, min_length=1, max_length=500)
    year: int | None = Field(default=None, ge=1000, le=3000)
    tags: list[str] | None = None
    authors: list[Annotated[str, Field(max_length=200)]] | None = Field(
        default=None, max_length=200)
    venue: str | None = Field(default=None, max_length=500)
    doi: str | None = Field(default=None, max_length=200)


class ChunkContext(BaseModel):
    """A chunk with its neighbours in reading order, for the source viewer."""

    chunk: Chunk
    document: DocumentInfo
    before: list[Chunk]
    after: list[Chunk]


def sse(event: str, data: dict[str, Any]) -> str:
    return f"event: {event}\ndata: {json.dumps(data, default=str)}\n\n"


class EvalRequest(BaseModel):
    gold_path: str = "gold/questions.jsonl"
    generate: bool = False
    name: str | None = None


# Header every state-changing request must carry. Browsers only let a page send a custom
# header cross-origin after a CORS preflight, which passes only for `api.cors_origins`, so a
# malicious site can't make a visitor's browser upload, edit or delete papers (CSRF).
CSRF_HEADER = "x-scholarrag-client"
_SAFE_METHODS = frozenset({"GET", "HEAD", "OPTIONS"})


class CsrfGuard:
    """Reject unsafe requests that lack CSRF_HEADER or come from a browser origin that is
    not allowed. Plain ASGI (not BaseHTTPMiddleware) so streamed answers are not buffered."""

    def __init__(self, app: ASGIApp, allowed_origins: Sequence[str]) -> None:
        self.app = app
        self.allowed = {o.rstrip("/") for o in allowed_origins}

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] == "http" and scope["method"] not in _SAFE_METHODS:
            headers = Headers(scope=scope)
            origin = headers.get("origin")
            if CSRF_HEADER not in headers:
                reason = f"missing {CSRF_HEADER} header"
            elif origin is not None and origin.rstrip("/") not in self.allowed:
                reason = f"origin {origin} is not in api.cors_origins"
            else:
                reason = None
            if reason is not None:
                log.warning("csrf_rejected", extra={"path": scope["path"], "reason": reason})
                response = JSONResponse({"detail": f"Forbidden: {reason}"}, status_code=403)
                await response(scope, receive, send)
                return
        await self.app(scope, receive, send)


def create_app(service: ScholarRAG | None = None) -> FastAPI:
    setup_logging("INFO")
    svc = service or ScholarRAG(load_settings())
    app = FastAPI(title="ScholarRAG", version=__version__)
    # Added first so CORS wraps it: preflights and 403s still get CORS headers.
    app.add_middleware(CsrfGuard, allowed_origins=svc.settings.api.cors_origins)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=svc.settings.api.cors_origins,
        allow_methods=["GET", "POST", "PATCH", "DELETE"],
        allow_headers=["content-type", CSRF_HEADER],
    )

    @app.get("/health")
    def health() -> dict[str, Any]:
        return {"status": "ok", "version": __version__}

    @app.get("/documents", response_model=list[DocumentInfo])
    def list_documents() -> list[DocumentInfo]:
        return svc.registry.list_documents()

    @app.post("/documents", response_model=UploadResult, status_code=201)
    async def upload(file: UploadFile = File(...)) -> UploadResult:  # noqa: B008
        name = file.filename or "upload.pdf"
        is_bib = Path(name).suffix.lower() == ".bib"
        if not (is_supported(Path(name)) or is_bib):
            raise HTTPException(
                415, f"supported file types: {', '.join((*SUPPORTED_SUFFIXES, '.bib'))}"
            )
        data = await file.read(MAX_UPLOAD_BYTES + 1)
        if len(data) > MAX_UPLOAD_BYTES:
            raise HTTPException(413, "file too large")
        digest = hashlib.sha256(data).hexdigest()
        if is_bib and len(data) > MAX_BIB_BYTES:
            raise HTTPException(413, ".bib file too large")
        if is_bib:
            # Kept next to the papers so a later `scholarrag ingest <raw_dir>` relinks too.
            raw_dir = svc.settings.paths.raw_dir
            raw_dir.mkdir(parents=True, exist_ok=True)
            target = raw_dir / f"{digest[:8]}_{_SAFE_NAME.sub('_', Path(name).name)[-120:]}"
            if not target.exists():  # same content re-uploaded: don't store another copy
                target.write_bytes(data)
            report = await run_in_threadpool(svc.link_bibtex, [target])
            return UploadResult(status="linked", bib_linked=report.bib_linked,
                                bib_unmatched=report.bib_unmatched)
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
        return UploadResult(status=doc.status if doc else "duplicate", document=doc,
                            ocr=bool(report.ocr_used))

    def _doc(doc_id: str) -> DocumentInfo:
        doc = svc.registry.get_document(doc_id)
        if doc is None:
            raise HTTPException(404, f"no document {doc_id}")
        return doc

    @app.get("/documents/{doc_id}", response_model=DocumentInfo)
    def get_document(doc_id: str) -> DocumentInfo:
        return _doc(doc_id)

    @app.patch("/documents/{doc_id}", response_model=DocumentInfo)
    def update_document(doc_id: str, req: DocumentUpdate) -> DocumentInfo:
        _doc(doc_id)
        tags = None if req.tags is None else sorted({t.strip() for t in req.tags if t.strip()})
        authors = None if req.authors is None else [a.strip() for a in req.authors if a.strip()]
        updated = svc.registry.update_document(doc_id, title=req.title, year=req.year,
                                               authors=authors, venue=req.venue, doi=req.doi,
                                               tags=tags)
        assert updated is not None
        return updated

    @app.get("/documents/{doc_id}/pdf")
    def document_pdf(doc_id: str) -> FileResponse:
        """The original file, served inline so the browser PDF viewer can jump to `#page=N`.
        Text inputs (.md, .txt, .tex) are served as UTF-8 plain text. Only files recorded in
        the registry are served."""
        doc = _doc(doc_id)
        path = Path(doc.path)
        if not path.is_file():
            raise HTTPException(410, "the source file has been moved or deleted")
        media_type = ("application/pdf" if path.suffix.lower() == ".pdf"
                      else "text/plain; charset=utf-8")
        return FileResponse(path, media_type=media_type,
                            content_disposition_type="inline", filename=path.name)

    @app.get("/chunks/{chunk_id}", response_model=ChunkContext)
    def chunk_context(chunk_id: str, context: int = Query(default=1, ge=0, le=5)) -> ChunkContext:
        chunk = svc.registry.get_chunks([chunk_id]).get(chunk_id)
        if chunk is None:
            raise HTTPException(404, f"no chunk {chunk_id}")
        siblings = svc.registry.chunks_for(chunk.doc_id)
        i = next(n for n, c in enumerate(siblings) if c.id == chunk_id)
        return ChunkContext(
            chunk=chunk,
            document=_doc(chunk.doc_id),
            before=siblings[max(0, i - context):i] if context else [],
            after=siblings[i + 1:i + 1 + context] if context else [],
        )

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

    @app.post("/query/stream")
    def query_stream(req: QueryRequest) -> StreamingResponse:
        """Server-sent events (FR-22): `retrieved`, then `token`*, optionally `checking`,
        then `done` with the full QueryResponse; `error` replaces `done` on failure."""

        def events() -> Iterator[str]:
            try:
                for name, data in svc.ask_stream(req.question, top_k=req.top_k,
                                                 filters=req.filters, check=req.check):
                    yield sse(name, data)
            except (LLMError, IndexMismatchError) as exc:
                yield sse("error", {"message": str(exc)})
            except Exception:  # never leave the client hanging on an open stream
                log.exception("stream_failed")
                yield sse("error", {"message": "internal error while answering"})

        return StreamingResponse(
            events(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    @app.post("/compare", response_model=CompareResponse)
    def compare(req: CompareRequest) -> CompareResponse:
        """Compare papers on one dimension: one cited answer per paper."""
        if not req.dimension.strip():
            raise HTTPException(422, "dimension must not be blank")
        if len(set(req.doc_ids)) < 2:
            raise HTTPException(422, "compare needs at least two different documents")
        try:
            return svc.compare(req.doc_ids, req.dimension, top_k=req.top_k, check=req.check)
        except KeyError as exc:
            raise HTTPException(404, f"no document {exc.args[0]}") from exc
        except LLMError as exc:
            raise HTTPException(503, str(exc)) from exc
        except IndexMismatchError as exc:
            raise HTTPException(409, str(exc)) from exc

    @app.post("/summarize", response_model=SummaryResponse)
    def summarize(req: SummarizeRequest) -> SummaryResponse:
        """Summarize papers: one cited summary per paper."""
        try:
            return svc.summarize(req.doc_ids, passages=req.passages, check=req.check)
        except KeyError as exc:
            raise HTTPException(404, f"no document {exc.args[0]}") from exc
        except NoTextError as exc:
            raise HTTPException(422, str(exc)) from exc
        except LLMError as exc:
            raise HTTPException(503, str(exc)) from exc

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
