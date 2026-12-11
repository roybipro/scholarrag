"""Paper summaries (US-7): which passages to read, and the prompt.

A question like "summarise this paper" matches no passage in particular, so similarity search
picks arbitrary ones. A summary instead reads passages spread over the paper's sections.
"""

from __future__ import annotations

from collections.abc import Sequence

from scholarrag.generation.prompt import REFUSAL, format_context
from scholarrag.ingest.sections import canonical_section
from scholarrag.models import Chunk, RetrievedChunk

SUMMARY_QUESTION = "Summarize this paper."
DEFAULT_PASSAGES = 10  # ~2,000 tokens at the default chunk size, so small local contexts fit

# Sections in the order they get passages when there are fewer passages than sections.
_PRIORITY = ("abstract", "conclusion", "results", "method", "introduction", "experiments",
             "discussion", "background", "related_work")
_SKIPPED = frozenset({"references", "acknowledgments", "appendix"})
_OTHER = "other"  # text before the first heading, and headings without a canonical name

SUMMARY_SYSTEM = f"""You are ScholarRAG, a careful research assistant.
Summarize one paper using ONLY the numbered passages taken from it.

Rules:
1. Write 4 to 7 plain sentences, in this order: the problem, the approach, the data or
   evaluation, the main findings (with their numbers), and the limitations the authors state.
   Leave out any of these the passages do not cover. No headings and no bullet points.
2. Every sentence must end with one or more citation markers like [1] or [2][3], where the
   number is the passage that supports it. Cite only passage numbers that exist.
3. Do not use outside knowledge. Do not invent methods, numbers, or results.
4. If the passages are unreadable or say nothing about a study, reply with exactly: "{REFUSAL}"
"""


def _spread(items: Sequence[int], n: int) -> list[int]:
    """`n` distinct items (n <= len) that divide the sequence evenly, ends excluded unless
    needed: the paper's own first and last chunks are picked separately."""
    return [items[(i + 1) * (len(items) + 1) // (n + 1) - 1] for i in range(n)]


def select_passages(chunks: Sequence[Chunk], limit: int = DEFAULT_PASSAGES) -> list[Chunk]:
    """Up to `limit` chunks that cover the paper, in reading order.

    The first and last body chunks come first: a chunk is labelled with the section it starts
    in, so a short abstract or conclusion can sit unlabelled inside them. Then sections take
    turns claiming one passage each, so a long method section cannot crowd out the results;
    within a section the passages are evenly spaced. References, acknowledgments and
    appendices are left out unless the paper has nothing else.
    """
    if limit < 1:
        raise ValueError("limit must be at least 1")
    names = [canonical_section(c.section) or _OTHER for c in chunks]
    body = [i for i, name in enumerate(names) if name not in _SKIPPED] or list(range(len(chunks)))
    if len(body) <= limit:
        return [chunks[i] for i in body]
    picked = {body[0]} if limit == 1 else {body[0], body[-1]}

    groups: dict[str, list[int]] = {}
    for i in body:
        if i not in picked:
            groups.setdefault(names[i], []).append(i)
    order = [name for name in (*_PRIORITY, _OTHER, *_SKIPPED) if name in groups]
    quota = dict.fromkeys(order, 0)
    left = limit - len(picked)
    while left:
        for name in order:
            if left and quota[name] < len(groups[name]):
                quota[name] += 1
                left -= 1
    for name in order:
        picked.update(_spread(groups[name], quota[name]))
    return [chunks[i] for i in sorted(picked)]


def as_retrieved(chunks: Sequence[Chunk], title: str) -> list[RetrievedChunk]:
    """Selected passages in the shape citations and checkers expect. They were not ranked by
    a search, so `score` is 0 and `dense_score` unset."""
    return [
        RetrievedChunk(chunk_id=c.id, doc_id=c.doc_id, title=title, page=c.page,
                       section=c.section, text=c.text, score=0.0, rank=rank, ocr=c.ocr)
        for rank, c in enumerate(chunks, start=1)
    ]


def build_summary_prompt(title: str, passages: Sequence[RetrievedChunk]) -> str:
    return (
        f"Passages from \"{title}\":\n\n{format_context(passages)}\n\n"
        "Summary (4 to 7 sentences, each ending with [n] citations):"
    )
