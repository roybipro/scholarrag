"""Claim-level faithfulness checking (FR-24..27): an LLM judge, or a cheaper NLI model.

Validate a checker against hand labels (Cohen's kappa, PRD section 11) before reporting
its numbers; `scholarrag claims rejudge --nli` labels the same claims with the NLI model so
both can be compared on one human set (FR-27).
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable, Sequence
from typing import Any, Protocol

import numpy as np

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


# Probabilities per NLI label ("entailment", "neutral", "contradiction") for each
# (premise, hypothesis) pair.
NliScorer = Callable[[Sequence[tuple[str, str]]], list[dict[str, float]]]

DEFAULT_NLI_MODEL = "cross-encoder/nli-deberta-v3-xsmall"
# NLI cross-encoders read at most 512 tokens (premise + claim). Default chunks are ~800 chars
# (~200 tokens), so a joined premise over this many chars would be cut off silently.
MAX_JOINED_PREMISE_CHARS = 1600


def _softmax(logits: Any) -> Any:
    z = np.asarray(logits, dtype=np.float64)
    z = np.exp(z - z.max(axis=1, keepdims=True))
    return z / z.sum(axis=1, keepdims=True)


class CrossEncoderNli:
    """NLI probabilities from a sentence-transformers cross-encoder (loaded on first use)."""

    def __init__(self, model: str = DEFAULT_NLI_MODEL) -> None:
        self.model = model
        self._encoder: Any = None
        self._labels: list[str] = []

    def __call__(self, pairs: Sequence[tuple[str, str]]) -> list[dict[str, float]]:
        if self._encoder is None:
            from sentence_transformers import CrossEncoder

            self._encoder = CrossEncoder(self.model)
            config = getattr(self._encoder, "config", None) or self._encoder.model.config
            id2label = config.id2label
            labels = [str(id2label[i]).lower() for i in range(len(id2label))]
            if "entailment" not in labels:
                # Otherwise every claim would quietly come out `unsupported`.
                raise ValueError(f"{self.model} is not an NLI model with an 'entailment' "
                                 f"label (labels: {labels})")
            self._labels = labels
        # Softmax here rather than via predict(apply_softmax=...), whose name and default
        # activation have changed across sentence-transformers releases.
        probs = _softmax(self._encoder.predict(list(pairs)))
        return [
            {label: float(p) for label, p in zip(self._labels, row, strict=True)}
            for row in probs
        ]


# Where a compound claim may be split into parts: semicolons, and clause-joining words.
_CLAIM_SPLIT = re.compile(r"\s*;\s+|,?\s+(?:and|but|while|whereas|although)\s+", re.IGNORECASE)
MIN_PART_WORDS = 3  # shorter pieces ("German" in "English and German") are not claims
MAX_CLAIM_PARTS = 4


def split_claim(text: str) -> list[str]:
    """Split a compound claim into the parts a reader would check separately.

    "X reaches 28.4 BLEU and was trained in one hour" -> ["X reaches 28.4 BLEU",
    "was trained in one hour"]. Pieces under MIN_PART_WORDS words stay joined to their
    neighbour, so noun lists ("English and German data") are not split. Returns [text]
    when there is nothing to split, or the claim would need more than MAX_CLAIM_PARTS parts.
    """
    pieces: list[str] = []
    last = 0
    for m in _CLAIM_SPLIT.finditer(text):
        pieces.append(text[last:m.start()])
        pieces.append(m.group(0))  # keep separators so short pieces can be re-joined verbatim
        last = m.end()
    pieces.append(text[last:])
    parts: list[str] = [pieces[0]]
    for sep, piece in zip(pieces[1::2], pieces[2::2], strict=True):
        if len(piece.split()) < MIN_PART_WORDS or len(parts[-1].split()) < MIN_PART_WORDS:
            parts[-1] += sep + piece
        else:
            parts.append(piece)
    parts = [p.strip().rstrip(".") for p in parts if p.strip()]
    if len(parts) < 2 or len(parts) > MAX_CLAIM_PARTS:
        return [text]
    return parts


# A sentence end: . ! or ? (and closing quotes/brackets), then a space and a new sentence.
_SENTENCE_END = re.compile(r"[.!?][\"')\]\u201d\u2019]*\s+(?=[\"'(\[\u201c\u2018]*[A-Z0-9])")
# ... unless the full stop belongs to an abbreviation or an initial ("Smith et al. 2020").
_ABBREVIATION = re.compile(
    r"(?:\b(?:al|e\.g|i\.e|cf|vs|etc|approx|resp|figs?|eqs?|secs?|refs?|tabs?|nos?|vol|pp|dr|prof)"
    r"|\b[A-Z])\.$", re.IGNORECASE)
MAX_WINDOW_SENTENCES = 3


def split_sentences(text: str) -> list[str]:
    """Sentences of `text`, with line breaks and repeated spaces collapsed."""
    text = " ".join(text.split())
    sentences: list[str] = []
    start = 0
    for m in _SENTENCE_END.finditer(text):
        if _ABBREVIATION.search(text, start, m.start() + 1):
            continue
        sentences.append(text[start:m.end()].strip())
        start = m.end()
    if text[start:]:
        sentences.append(text[start:])
    return sentences


def sentence_windows(text: str, max_sentences: int = MAX_WINDOW_SENTENCES) -> list[str]:
    """Every run of 1 to `max_sentences` consecutive sentences shorter than the whole text."""
    sentences = split_sentences(text)
    return [
        " ".join(sentences[i:i + size])
        for size in range(1, min(max_sentences, len(sentences) - 1) + 1)
        for i in range(len(sentences) - size + 1)
    ]


class NLIJudge:
    """Label claims by the entailment probability of the claim given its cited passages.

    Each cited passage is scored on its own, and, when a claim cites several, their
    concatenation too (a claim can need two passages together) as long as it fits the
    model's input (`MAX_JOINED_PREMISE_CHARS`); the best entailment probability decides:
    >= `supported` is supported, >= `partial` partially_supported, otherwise unsupported.

    The model misses a claim stated word for word once other sentences surround it, so each
    passage is also scored in short windows (`sentence_windows`). A window can drop the
    context that makes a claim false ("It is often believed that X. We found otherwise."),
    so a passage's windows count only when their best entailment probability is higher than
    the best contradiction probability among them.

    NLI scores are close to 0 or 1, so one false half sinks a whole compound claim. When a
    claim is not supported as a whole, its parts (`split_claim`) are scored too, and if any
    part is supported the claim is partially_supported. A supported claim is never split,
    so a bad split cannot lower its label. No LLM call, so it is cheap to run on every answer.
    """

    def __init__(self, model: str = DEFAULT_NLI_MODEL, *, supported: float = 0.5,
                 partial: float = 0.2, scorer: NliScorer | None = None) -> None:
        if not 0.0 <= partial <= supported <= 1.0:
            raise ValueError("need 0 <= partial <= supported <= 1")
        self.supported = supported
        self.partial = partial
        self.scorer: NliScorer = scorer or CrossEncoderNli(model)
        self.name = f"nli:{model}"

    def label(self, claims: Sequence[Claim], chunks: Sequence[RetrievedChunk]) -> list[Claim]:
        out = []
        for claim in claims:
            cited = [chunks[n - 1] for n in claim.citations if 1 <= n <= len(chunks)]
            if not cited:
                out.append(claim.model_copy(update={"label": "no_citation"}))
                continue
            premises = [c.text for c in cited]
            windows = [sentence_windows(text) for text in premises]
            joined = "\n\n".join(premises)
            if len(premises) > 1 and len(joined) <= MAX_JOINED_PREMISE_CHARS:
                premises.append(joined)
            entail = self._best(premises, windows, claim.text)
            label: ClaimLabel = (
                "supported" if entail >= self.supported
                else "partially_supported" if entail >= self.partial
                else "unsupported"
            )
            rationale = f"entailment probability {entail:.2f}"
            parts = split_claim(claim.text) if label != "supported" else []
            if len(parts) > 1:
                ok = sum(self._best(premises, windows, part) >= self.supported
                         for part in parts)
                rationale += f"; {ok} of {len(parts)} parts supported"
                if ok:
                    label = "partially_supported"
            out.append(claim.model_copy(update={"label": label, "rationale": rationale}))
        return out

    def _best(self, premises: Sequence[str], windows: Sequence[Sequence[str]],
              hypothesis: str) -> float:
        """Best entailment probability over whole premises and each passage's windows."""
        probs = self.scorer([(p, hypothesis) for p in premises])
        best = max(row.get("entailment", 0.0) for row in probs)
        pairs = [(w, hypothesis) for group in windows for w in group]
        if best >= self.supported or not pairs:
            return best
        # A separate call: in one batch, windows would be padded to the length of the whole
        # passages, which makes scoring several times slower.
        probs = self.scorer(pairs)
        start = 0
        for group in windows:
            rows = probs[start:start + len(group)]
            start += len(group)
            entail = max((row.get("entailment", 0.0) for row in rows), default=0.0)
            contradict = max((row.get("contradiction", 0.0) for row in rows), default=0.0)
            if entail > contradict:
                best = max(best, entail)
        return best


def faithfulness_score(claims: Sequence[Claim]) -> float | None:
    """Supported claims / total claims (FR-25). None when there is nothing to score."""
    if not claims:
        return None
    return round(sum(c.label == "supported" for c in claims) / len(claims), 4)
