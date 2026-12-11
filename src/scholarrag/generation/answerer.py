"""End-to-end question answering: retrieve -> threshold -> generate -> cite -> check (PRD 8)."""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any

from scholarrag.config import Settings
from scholarrag.generation.citations import is_refusal, resolve_citations, split_claims
from scholarrag.generation.faithfulness import FaithfulnessChecker, faithfulness_score
from scholarrag.generation.llm import LLM
from scholarrag.generation.prompt import REFUSAL, SYSTEM_PROMPT, build_user_prompt
from scholarrag.generation.summary import (
    SUMMARY_QUESTION,
    SUMMARY_SYSTEM,
    build_summary_prompt,
)
from scholarrag.logs import StageTimer, get_logger
from scholarrag.models import Filters, QueryResponse, RetrievedChunk
from scholarrag.retrieval.retriever import Retriever

log = get_logger("query")

StreamEvent = tuple[str, dict[str, Any]]  # (event name, JSON-serialisable payload)


class Answerer:
    def __init__(
        self,
        settings: Settings,
        retriever: Retriever | None,  # None: only `summarize`, which does not search
        llm: LLM,
        checker: FaithfulnessChecker | None,
    ) -> None:
        self.settings = settings
        self.retriever = retriever
        self.llm = llm
        self.checker = checker

    def _retrieve(
        self, question: str, top_k: int | None, filters: Filters | None, timer: StageTimer
    ) -> tuple[list[RetrievedChunk], QueryResponse | None]:
        """Retrieve; returns a refusal response if nothing clears the FR-23 threshold."""
        assert self.retriever is not None
        chunks = self.retriever.retrieve(question, top_k=top_k, filters=filters, timer=timer)
        threshold = self.settings.retrieval.min_score
        best = max((c.dense_score or 0.0 for c in chunks), default=0.0)
        if not chunks or (threshold is not None and best < threshold):
            log.info(
                "query_refused_low_score",
                extra={"best_score": best, "threshold": threshold, "latency_ms": timer.ms},
            )
            return chunks, QueryResponse(
                question=question, answer=REFUSAL, refused=True,
                retrieved_chunks=chunks, latency_ms=timer.ms,
            )
        return chunks, None

    def _finish(
        self,
        question: str,
        answer: str,
        chunks: list[RetrievedChunk],
        timer: StageTimer,
        check: bool | None,
    ) -> QueryResponse:
        """Refusal detection, citation resolution and the faithfulness check."""
        answer = answer.strip()
        if is_refusal(answer):
            resp = QueryResponse(
                question=question, answer=answer, refused=True,
                retrieved_chunks=chunks, latency_ms=timer.ms,
            )
        else:
            claims = split_claims(answer)
            citations, invalid = resolve_citations(claims, answer, chunks)
            faith = None
            if self.wants_check(check):
                assert self.checker is not None
                with timer.stage("check"):
                    claims = self.checker.label(claims, chunks)
                faith = faithfulness_score(claims)
            else:
                claims = [
                    c.model_copy(update={"label": "no_citation"}) if not c.citations else c
                    for c in claims
                ]
            resp = QueryResponse(
                question=question,
                answer=answer,
                citations=citations,
                invalid_citations=invalid,
                claims=claims,
                faithfulness=faith,
                retrieved_chunks=chunks,
                latency_ms=timer.ms,
            )
        log.info(
            "query",
            extra={
                "llm": self.llm.name,
                "top_k": len(chunks),
                "refused": resp.refused,
                "faithfulness": resp.faithfulness,
                "invalid_citations": resp.invalid_citations,
                "latency_ms": timer.ms,
            },
        )
        return resp

    def wants_check(self, check: bool | None) -> bool:
        enabled = self.settings.faithfulness.enabled if check is None else check
        return enabled and self.checker is not None

    def ask(
        self,
        question: str,
        top_k: int | None = None,
        filters: Filters | None = None,
        check: bool | None = None,
    ) -> QueryResponse:
        timer = StageTimer()
        chunks, refusal = self._retrieve(question, top_k, filters, timer)
        if refusal is not None:
            return refusal
        with timer.stage("generate"):
            answer = self.llm.complete(SYSTEM_PROMPT, build_user_prompt(question, chunks))
        return self._finish(question, answer, chunks, timer, check)

    def summarize(
        self, title: str, passages: list[RetrievedChunk], check: bool | None = None
    ) -> QueryResponse:
        """Summarize one paper from the given passages (US-7), with the same citation
        resolution and faithfulness check as an answer."""
        timer = StageTimer()
        with timer.stage("generate"):
            answer = self.llm.complete(SUMMARY_SYSTEM, build_summary_prompt(title, passages))
        return self._finish(SUMMARY_QUESTION, answer, passages, timer, check)

    def ask_stream(
        self,
        question: str,
        top_k: int | None = None,
        filters: Filters | None = None,
        check: bool | None = None,
    ) -> Iterator[StreamEvent]:
        """Streaming variant of `ask` (FR-22). Yields, in order:
        ("retrieved", {"chunks": [...]}) -> ("token", {"text": ...})* ->
        ("checking", {}) if the faithfulness check runs -> ("done", QueryResponse).
        Sources arrive first, so a UI can show them while the answer is written."""
        timer = StageTimer()
        chunks, refusal = self._retrieve(question, top_k, filters, timer)
        yield "retrieved", {"chunks": [c.model_dump() for c in chunks]}
        if refusal is not None:
            yield "done", refusal.model_dump()
            return
        parts: list[str] = []
        with timer.stage("generate"):
            for delta in self.llm.stream(SYSTEM_PROMPT, build_user_prompt(question, chunks)):
                parts.append(delta)
                yield "token", {"text": delta}
        answer = "".join(parts)
        if self.wants_check(check) and not is_refusal(answer.strip()):
            yield "checking", {}
        yield "done", self._finish(question, answer, chunks, timer, check).model_dump()
