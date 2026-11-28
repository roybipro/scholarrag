"""Grounded-answer prompt (FR-18, FR-19)."""

from __future__ import annotations

from collections.abc import Sequence

from scholarrag.models import RetrievedChunk

REFUSAL = "I cannot find this in the provided papers."

SYSTEM_PROMPT = f"""You are ScholarRAG, a careful research assistant.
Answer the question using ONLY the numbered context passages from the user's papers.

Rules:
1. Every sentence that states a fact must end with one or more citation markers like [1] or [2][3],
   where the number is the passage that supports it. Cite only passage numbers that exist.
2. Do not use outside knowledge. Do not invent papers, numbers, or results.
3. If the passages do not contain the answer, reply with exactly: "{REFUSAL}"
4. Be concise and precise. Prefer the papers' own terminology."""


def format_context(chunks: Sequence[RetrievedChunk]) -> str:
    blocks = []
    for i, c in enumerate(chunks, start=1):
        where = f"{c.title}, p.{c.page}"
        if c.section:
            where += f", {c.section}"
        blocks.append(f"[{i}] ({where})\n{c.text}")
    return "\n\n".join(blocks)


def build_user_prompt(question: str, chunks: Sequence[RetrievedChunk]) -> str:
    return (
        f"Context passages:\n\n{format_context(chunks)}\n\n"
        f"Question: {question}\n\n"
        "Answer (with [n] citations after every factual sentence):"
    )
