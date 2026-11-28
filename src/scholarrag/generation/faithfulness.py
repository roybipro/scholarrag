"""Claim-level faithfulness checking with an LLM judge (FR-24..26).

Validate this checker against hand labels (Cohen's kappa, PRD section 11) before
reporting its numbers. An NLI-based checker (FR-27) can implement the same interface.
"""

from __future__ import annotations

import json
import re
from collections.abc import Sequence
from typing import Protocol

from scholarrag.generation.llm import LLM
from scholarrag.models import Claim, ClaimLabel, RetrievedChunk

JUDGE_SYSTEM = """You verify whether a claim is supported by source passages.
Labels:
- supported: the passages state the claim or directly entail it.
- partially_supported: part of the claim is supported, but part is missing,
  overstated, or different.
- unsupported: the passages do not support the claim, or contradict it.
Respond with JSON only: {"label": "<label>", "rationale": "<one short sentence>"}"""

_LABELS: tuple[ClaimLabel, ...] = ("partially_supported", "unsupported", "supported")


class FaithfulnessChecker(Protocol):
    name: str

    def label(self, claims: Sequence[Claim], chunks: Sequence[RetrievedChunk]) -> list[Claim]: ...


def parse_label(raw: str) -> tuple[ClaimLabel, str | None]:
    m = re.search(r"\{.*\}", raw, re.S)
    if m:
        try:
            obj = json.loads(m.group(0))
            label = str(obj.get("label", "")).strip().lower().replace(" ", "_")
            for known in _LABELS:
                if label == known:
                    return known, obj.get("rationale")
        except json.JSONDecodeError:
            pass
    low = raw.lower().replace(" ", "_")
    for known in _LABELS:  # order matters: "partially_supported" contains "supported"
        if known in low:
            return known, None
    return "unsupported", "judge output could not be parsed"


class LLMJudge:
    def __init__(self, llm: LLM) -> None:
        self.llm = llm
        self.name = f"llm-judge:{llm.name}"

    def label(self, claims: Sequence[Claim], chunks: Sequence[RetrievedChunk]) -> list[Claim]:
        out = []
        for claim in claims:
            cited = [chunks[n - 1] for n in claim.citations if 1 <= n <= len(chunks)]
            if not cited:
                out.append(claim.model_copy(update={"label": "no_citation"}))
                continue
            sources = "\n\n".join(
                f"Passage ({c.title}, p.{c.page}):\n{c.text}" for c in cited
            )
            raw = self.llm.complete(JUDGE_SYSTEM, f"{sources}\n\nClaim: {claim.text}\n\nJSON:")
            label, rationale = parse_label(raw)
            out.append(claim.model_copy(update={"label": label, "rationale": rationale}))
        return out


def faithfulness_score(claims: Sequence[Claim]) -> float | None:
    """Supported claims / total claims (FR-25). None when there is nothing to score."""
    if not claims:
        return None
    return round(sum(c.label == "supported" for c in claims) / len(claims), 4)
