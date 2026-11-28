from __future__ import annotations

import json

from scholarrag.generation.citations import (
    is_refusal,
    markers_in,
    resolve_citations,
    split_claims,
    strip_markers,
)
from scholarrag.generation.faithfulness import LLMJudge, faithfulness_score, parse_label
from scholarrag.generation.llm import FakeLLM
from scholarrag.generation.prompt import REFUSAL, build_user_prompt
from scholarrag.models import Claim, Filters, RetrievedChunk
from scholarrag.service import ScholarRAG


def _chunk(i: int, text: str) -> RetrievedChunk:
    return RetrievedChunk(chunk_id=f"c{i}", doc_id=f"d{i}", title=f"Paper {i}", page=i,
                          text=text, score=0.9, rank=i, dense_score=0.9)


def test_markers_and_strip() -> None:
    assert markers_in("A [1]. B [2, 3][1].") == [1, 2, 3]
    assert strip_markers("Dense retrieval helps [1].") == "Dense retrieval helps."


def test_split_claims_attaches_trailing_markers() -> None:
    answer = "Dense retrieval reduces hallucination. [1]\nHybrid search improved recall [2][3]."
    claims = split_claims(answer)
    assert [c.citations for c in claims] == [[1], [2, 3]]
    assert claims[1].text == "Hybrid search improved recall."


def test_split_claims_flags_uncited_sentences() -> None:
    claims = split_claims("Grounding works well [1]. Also it is very fast overall.")
    assert claims[1].citations == []


def test_resolve_citations_rejects_out_of_range() -> None:
    chunks = [_chunk(1, "Dense retrieval reduces hallucination. Other stuff here.")]
    answer = "Dense retrieval reduces hallucination [1]. Made up [4]."
    claims = split_claims(answer)
    citations, invalid = resolve_citations(claims, answer, chunks)
    assert [c.index for c in citations] == [1]
    assert citations[0].quote == "Dense retrieval reduces hallucination."
    assert invalid == [4]


def test_refusal_detection() -> None:
    assert is_refusal(REFUSAL)
    assert is_refusal("I cannot find this in the provided papers")
    assert not is_refusal("Dense retrieval reduces hallucination [1].")


def test_prompt_numbers_context() -> None:
    prompt = build_user_prompt("Q?", [_chunk(1, "alpha"), _chunk(2, "beta")])
    assert "[1] (Paper 1, p.1)\nalpha" in prompt and "[2] (Paper 2, p.2)" in prompt


def test_parse_label_variants() -> None:
    assert parse_label('{"label": "supported", "rationale": "ok"}') == ("supported", "ok")
    assert parse_label('Sure! {"label": "partially supported"}')[0] == "partially_supported"
    assert parse_label("The claim is partially_supported.")[0] == "partially_supported"
    assert parse_label("garbage")[0] == "unsupported"


def test_judge_labels_and_score() -> None:
    def responder(_s: str, user: str) -> str:
        label = "unsupported" if "moon" in user else "supported"
        return json.dumps({"label": label})

    chunks = [_chunk(1, "Grounding reduces hallucination.")]
    claims = [
        Claim(text="Grounding reduces hallucination.", citations=[1]),
        Claim(text="The moon is cheese.", citations=[1]),
        Claim(text="No source here at all.", citations=[]),
    ]
    labelled = LLMJudge(FakeLLM(responder)).label(claims, chunks)
    assert [c.label for c in labelled] == ["supported", "unsupported", "no_citation"]
    assert faithfulness_score(labelled) == round(1 / 3, 4)
    assert faithfulness_score([]) is None


def test_ask_end_to_end(service: ScholarRAG) -> None:
    resp = service.ask("Does dense retrieval reduce hallucination?")
    assert not resp.refused
    assert resp.citations and resp.citations[0].index == 1
    assert resp.citations[0].chunk_id == resp.retrieved_chunks[0].chunk_id
    assert resp.claims[0].label == "supported"
    assert resp.faithfulness == 1.0
    assert {"retrieve", "generate", "check"} <= set(resp.latency_ms)


def test_ask_flags_invalid_and_unsupported(service: ScholarRAG, fake_llm: FakeLLM) -> None:
    fake_llm.responder = lambda s, u: (
        '{"label": "unsupported"}' if "Claim:" in u
        else "This fabricated statement is wrong [1]. Another one here [42]."
    )
    resp = service.ask("anything", top_k=3)
    assert resp.invalid_citations == [42]
    assert [c.label for c in resp.claims] == ["unsupported", "no_citation"]
    assert resp.faithfulness == 0.0


def test_ask_llm_refusal(service: ScholarRAG) -> None:
    resp = service.ask("What is the best pizza topping?")
    assert resp.refused and resp.claims == []


def test_ask_score_threshold_refuses_without_llm(service: ScholarRAG, fake_llm: FakeLLM) -> None:
    service.settings.retrieval.min_score = 0.99
    resp = service.ask("zebra quantum saxophone")
    assert resp.refused and resp.answer == REFUSAL
    assert fake_llm.calls == []


def test_ask_without_check(service: ScholarRAG, fake_llm: FakeLLM) -> None:
    resp = service.ask("dense retrieval", check=False)
    assert resp.faithfulness is None
    assert len(fake_llm.calls) == 1


def test_ask_with_filters_no_match(service: ScholarRAG) -> None:
    resp = service.ask("x", filters=Filters(doc_ids=["d_nope"]))
    assert resp.refused and resp.retrieved_chunks == []
