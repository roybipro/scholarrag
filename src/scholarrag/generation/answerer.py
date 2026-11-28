"""End-to-end question answering: retrieve -> threshold -> generate -> cite -> check (PRD 8)."""

from __future__ import annotations

from scholarrag.config import Settings
from scholarrag.generation.citations import is_refusal, resolve_citations, split_claims
from scholarrag.generation.faithfulness import FaithfulnessChecker, faithfulness_score
from scholarrag.generation.llm import LLM
from scholarrag.generation.prompt import REFUSAL, SYSTEM_PROMPT, build_user_prompt
from scholarrag.logs import StageTimer, get_logger
from scholarrag.models import Filters, QueryResponse
from scholarrag.retrieval.retriever import Retriever

log = get_logger("query")


class Answerer:
    def __init__(
        self,
        settings: Settings,
        retriever: Retriever,
        llm: LLM,
        checker: FaithfulnessChecker | None,
    ) -> None:
        self.settings = settings
        self.retriever = retriever
        self.llm = llm
        self.checker = checker

    def ask(
        self,
        question: str,
        top_k: int | None = None,
        filters: Filters | None = None,
        check: bool | None = None,
    ) -> QueryResponse:
        timer = StageTimer()
        chunks = self.retriever.retrieve(question, top_k=top_k, filters=filters, timer=timer)

        threshold = self.settings.retrieval.min_score
        best = max((c.dense_score or 0.0 for c in chunks), default=0.0)
        if not chunks or (threshold is not None and best < threshold):
            log.info(
                "query_refused_low_score",
                extra={"best_score": best, "threshold": threshold, "latency_ms": timer.ms},
            )
            return QueryResponse(
                question=question, answer=REFUSAL, refused=True,
                retrieved_chunks=chunks, latency_ms=timer.ms,
            )

        with timer.stage("generate"):
            answer = self.llm.complete(SYSTEM_PROMPT, build_user_prompt(question, chunks))

        if is_refusal(answer):
            resp = QueryResponse(
                question=question, answer=answer, refused=True,
                retrieved_chunks=chunks, latency_ms=timer.ms,
            )
        else:
            claims = split_claims(answer)
            citations, invalid = resolve_citations(claims, answer, chunks)
            do_check = self.settings.faithfulness.enabled if check is None else check
            faith = None
            if do_check and self.checker is not None:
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
