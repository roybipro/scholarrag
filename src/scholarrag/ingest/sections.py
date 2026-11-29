"""Section heading detection for research papers (FR-4).

Heuristic and layout-free: works on the cleaned per-page text from `pipeline.extract_document`.
A line is a heading when it is short and either
  * a known unnumbered heading ("Abstract", "References", "Acknowledgments", ...), or
  * numbered ("3 Method", "3.2 Training details", "IV. RESULTS") with numbering that
    progresses through the document (this rejects list items and table rows), or
  * a lettered appendix heading ("A Proofs") after the references / conclusion.
Each chunk gets the top-level section it starts in; subsections are chunk boundaries too.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass

# Canonical names used for filters and reports; headings keep their own text as the label.
_CANONICAL: dict[str, tuple[str, ...]] = {
    "abstract": ("abstract",),
    "introduction": ("introduction", "intro", "motivation"),
    "related_work": ("related work", "related works", "prior work", "literature review",
                     "previous work", "related literature"),
    "background": ("background", "preliminaries", "problem formulation", "problem setup",
                   "problem statement", "notation"),
    "method": ("method", "methods", "methodology", "approach", "our approach", "model",
               "proposed method", "framework", "materials and methods", "system design",
               "architecture", "patients and methods", "methods and materials",
               "subjects and methods", "study design", "proposed approach"),
    "experiments": ("experiments", "experiment", "experimental setup", "experimental results",
                    "evaluation", "setup", "experimental settings", "implementation details",
                    "datasets", "data"),
    "results": ("results", "main results", "results and discussion", "analysis",
                "ablation", "ablation study", "ablations", "findings"),
    "discussion": ("discussion", "limitations", "error analysis", "ethics statement",
                   "broader impact", "ethical considerations"),
    "conclusion": ("conclusion", "conclusions", "conclusion and future work",
                   "conclusions and future work", "summary", "future work",
                   "concluding remarks"),
    "acknowledgments": ("acknowledgments", "acknowledgements", "acknowledgment",
                        "acknowledgement"),
    "references": ("references", "bibliography", "works cited"),
    "appendix": ("appendix", "appendices", "supplementary material"),
}
_LOOKUP = {alias: canon for canon, aliases in _CANONICAL.items() for alias in aliases}
# Unnumbered headings are matched against the alias list, minus words that often appear
# alone on a line inside figures and tables.
_AMBIGUOUS = {"model", "data", "setup", "framework", "architecture", "notation", "summary",
              "analysis", "datasets", "intro", "motivation", "approach", "findings"}
# Sections that stay unnumbered even in papers with numbered headings.
_FRONT_BACK = {"abstract", "acknowledgments", "references", "appendix", "discussion"}
_BACK_MATTER = {"references", "conclusion", "appendix", "acknowledgments"}

_MAX_HEADING_CHARS = 70
_NUMBERED = re.compile(
    r"^(?P<num>\d{1,2}(?:\.\d{1,2}){0,3}|[IVX]{1,5})(?P<dot>\.?)\s+(?P<title>[A-Z].*)$"
)
_LETTERED = re.compile(r"^(?:Appendix\s+)?(?P<num>[A-H](?:\.\d{1,2})*)\.?\s+(?P<title>[A-Z].*)$")
# "Abstract—We study ..." / "ABSTRACT: ..." (heading inline with the first sentence).
_INLINE_ABSTRACT = re.compile(r"^abstract\s*[:.\u2013\u2014-]\s*\S", re.I)
_ROMAN = {"I": 1, "II": 2, "III": 3, "IV": 4, "V": 5, "VI": 6, "VII": 7, "VIII": 8,
          "IX": 9, "X": 10, "XI": 11, "XII": 12}


@dataclass(frozen=True)
class Heading:
    page: int  # 1-based
    offset: int  # character offset of the heading line within that page's text
    title: str  # heading text without its number, e.g. "Experimental Setup"
    number: str | None  # "3", "3.2", "IV", "A"; None for unnumbered headings
    level: int  # 1 = top-level section, 2+ = subsection

    @property
    def canonical(self) -> str | None:
        return canonical_section(self.title)


def _norm(title: str) -> str:
    key = re.sub(r"[^a-z ]+", " ", title.lower())
    return re.sub(r"\s+", " ", key).strip()


def canonical_section(title: str | None) -> str | None:
    """Map a heading to a canonical name ("Experimental Setup" -> "experiments")."""
    if not title:
        return None
    key = _norm(title)
    if key in _LOOKUP:
        return _LOOKUP[key]
    words = key.split()
    for n in (3, 2, 1):  # "Results on GLUE", "Method: dense retrieval"
        head = " ".join(words[:n])
        if len(words) > n and head in _LOOKUP:
            return _LOOKUP[head]
    return None


def section_matches(section: str | None, wanted: Sequence[str]) -> bool:
    """Filter helper: match on canonical name or case-insensitive heading text."""
    if section is None:
        return False
    low = section.lower()
    canon = canonical_section(section)
    return any(w.lower() in (low, canon) for w in wanted)


def _looks_like_title(title: str) -> bool:
    t = title.strip()
    if not 2 <= len(t) <= _MAX_HEADING_CHARS or t.endswith((".", ",", ";", ":")):
        return False
    words = t.split()
    if len(words) > 10:
        return False
    compact = t.replace(" ", "")
    if sum(ch.isalpha() for ch in compact) < 0.7 * len(compact):
        return False  # table rows, equations, "3 0.85 0.91"
    # Headings are Title Case or UPPER CASE: at least half the long words are capitalised.
    long_words = [w for w in words if len(w) > 3 and w[0].isalpha()]
    caps = sum(w[0].isupper() for w in long_words)
    return not long_words or caps * 2 >= len(long_words)


def _to_int(num: str) -> int | None:
    return int(num) if num.isdigit() else _ROMAN.get(num)


def detect_headings(pages: Sequence[str]) -> list[Heading]:
    headings: list[Heading] = []
    last_top: int | None = None  # last accepted top-level number
    # Numbering style, fixed by the first top-level heading: roman or arabic, and whether a
    # dot follows the number ("1 Introduction" vs "1. Introduction"). This rejects numbered
    # lists in the body, which usually use the other style.
    roman: bool | None = None
    dotted: bool | None = None
    back_matter = False  # references / conclusion seen -> lettered appendices allowed
    have_abstract = False

    for page_no, text in enumerate(pages, start=1):
        offset = 0
        for raw in text.split("\n"):
            line_start = offset
            offset += len(raw) + 1
            line = raw.strip()
            if not line or len(line) > 120:
                continue

            if not have_abstract and _INLINE_ABSTRACT.match(line):
                headings.append(Heading(page_no, line_start, "Abstract", None, 1))
                have_abstract = True
                continue

            bare = line.rstrip(":").strip()
            key = _norm(bare)
            canon = _LOOKUP.get(key)
            if (
                canon is not None
                and key not in _AMBIGUOUS
                and bare[0].isupper()
                and len(bare) <= _MAX_HEADING_CHARS
                and (last_top is None or canon in _FRONT_BACK)
            ):
                headings.append(Heading(page_no, line_start, bare, None, 1))
                have_abstract |= canon == "abstract"
                back_matter |= canon in _BACK_MATTER
                continue

            m = _NUMBERED.match(line)
            if m and _looks_like_title(m.group("title")):
                num = m.group("num")
                is_roman = not num[0].isdigit()
                parts = num.split(".")
                top = _to_int(parts[0])
                is_dotted = bool(m.group("dot"))
                if top is None or (roman is not None and is_roman != roman):
                    continue
                level = len(parts)
                if level == 1:
                    ok = (top <= 2) if last_top is None else (last_top < top <= last_top + 2)
                    if not ok or (dotted is not None and is_dotted != dotted):
                        continue
                    last_top, roman, dotted = top, is_roman, is_dotted
                elif top != last_top:
                    continue  # a subsection must belong to the current section
                title = m.group("title").strip()
                headings.append(Heading(page_no, line_start, title, num, level))
                back_matter |= canonical_section(title) in _BACK_MATTER
                continue

            if back_matter:
                m = _LETTERED.match(line)
                if m and _looks_like_title(m.group("title")):
                    num = m.group("num")
                    headings.append(Heading(page_no, line_start, m.group("title").strip(), num,
                                            num.count(".") + 1))
    return headings


def section_at(headings: Sequence[Heading], page: int, offset: int) -> str | None:
    """Top-level section title in effect at (page, offset); None before the first heading."""
    current: str | None = None
    for h in headings:
        if (h.page, h.offset) > (page, offset):
            break
        if h.level == 1:
            current = h.title
    return current
