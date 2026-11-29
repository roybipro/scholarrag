"""BibTeX parsing and linking entries to ingested documents (FR-6).

Dependency-free parser for the subset of BibTeX that reference managers export: `@type{key,
field = {braced} | "quoted" | bare, ...}`. `@string`, `@comment` and `@preamble` blocks are
skipped. Entries are linked to documents by DOI first (a DOI found in the document's text),
then by normalised title, with a close-match fallback for small title differences.
"""

from __future__ import annotations

import difflib
import re
import unicodedata
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from pathlib import Path

_SKIP_TYPES = {"string", "comment", "preamble"}
_DOI = re.compile(r"\b(10\.\d{4,9}/[^\s\"<>{}]+)", re.I)
_DOI_PREFIX = re.compile(r"^(?:https?://(?:dx\.)?doi\.org/|doi:\s*)", re.I)
_ACCENTS = {"\"": "\u0308", "'": "\u0301", "`": "\u0300", "^": "\u0302", "~": "\u0303",
            "c": "\u0327", "=": "\u0304", ".": "\u0307", "u": "\u0306", "v": "\u030c",
            "H": "\u030b"}
_ACCENT_CMD = re.compile(r"\\([\"'`^~c=.uvH])\s*\{?\s*([A-Za-z])\s*\}?")
_LETTERS = {"ss": "ß", "o": "ø", "O": "Ø", "ae": "æ", "AE": "Æ", "aa": "å", "AA": "Å",
            "l": "ł", "L": "Ł"}
# Whole command names only, so \l never eats the start of \left.
_LETTER_CMD = re.compile(r"\{?\\(" + "|".join(_LETTERS) + r")(?![A-Za-z])\s*\{?\}?\}?")
_SPECIAL = {r"\&": "&", r"\%": "%", r"\_": "_", "--": "\u2013", "~": " "}
_CMD_ARG = re.compile(r"\\[a-zA-Z]+\s*\{([^{}]*)\}")
_KEY = re.compile(r"\s*([^,\s]+)\s*,")
_FIELD_NAME = re.compile(r"([A-Za-z][\w\-]*)\s*=")
_BARE = re.compile(r"[^,}#\s]+")
_CLOSE_MATCH = 0.92
_MIN_TITLE_CHARS = 12


@dataclass(frozen=True)
class BibEntry:
    key: str
    entry_type: str
    title: str | None
    authors: tuple[str, ...]
    year: int | None
    venue: str | None
    doi: str | None
    fields: Mapping[str, str] = field(default_factory=dict, compare=False, hash=False)


def latex_to_unicode(text: str) -> str:
    """Turn common LaTeX escapes into Unicode and drop grouping braces."""
    text = _ACCENT_CMD.sub(
        lambda m: unicodedata.normalize("NFC", m.group(2) + _ACCENTS[m.group(1)]), text
    )
    text = _LETTER_CMD.sub(lambda m: _LETTERS[m.group(1)], text)
    for src, dst in _SPECIAL.items():
        text = text.replace(src, dst)
    for _ in range(3):  # \emph{\textbf{x}}
        new = _CMD_ARG.sub(r"\1", text)
        if new == text:
            break
        text = new
    text = text.replace("{", "").replace("}", "")
    return " ".join(text.split())


def normalize_doi(doi: str | None) -> str | None:
    """Bare lowercase DOI ("10.1234/abc"), or None if `doi` doesn't look like one."""
    if not doi:
        return None
    doi = _DOI_PREFIX.sub("", doi.strip()).rstrip(".,;)]")
    return doi.lower() if doi.startswith("10.") else None


def normalize_title(title: str) -> str:
    """Lowercase, accents folded, punctuation dropped: the key used for title matching."""
    folded = unicodedata.normalize("NFKD", title)
    folded = "".join(c for c in folded if not unicodedata.combining(c)).lower()
    return " ".join(re.sub(r"[^a-z0-9]+", " ", folded).split())


def _split_authors(raw: str) -> tuple[str, ...]:
    names = []
    for part in re.split(r"\s+and\s+", latex_to_unicode(raw)):
        part = part.strip()
        if not part or part.lower() == "others":
            continue
        if "," in part:  # "Last, First" or "Last, Jr, First"
            pieces = [p.strip() for p in part.split(",")]
            part = " ".join([*pieces[1:][::-1], pieces[0]])
        names.append(" ".join(part.split()))
    return tuple(names)


class _Scanner:
    def __init__(self, text: str, pos: int) -> None:
        self.s = text
        self.i = pos

    def skip_ws(self) -> None:
        while self.i < len(self.s) and self.s[self.i].isspace():
            self.i += 1

    def peek(self) -> str:
        return self.s[self.i] if self.i < len(self.s) else ""

    def read_until(self, close: str) -> str:
        """Read up to the matching `close` (the opening char is already consumed)."""
        depth, start = 0, self.i
        while self.i < len(self.s):
            c = self.s[self.i]
            if c == "\\":
                self.i += 2
                continue
            if c == "{":
                depth += 1
            elif c == "}" and depth > 0:
                depth -= 1
            elif c == close and depth == 0:
                out = self.s[start:self.i]
                self.i += 1
                return out
            self.i += 1
        raise ValueError("unterminated value")

    def read_value(self) -> str:
        """One field value: braced, quoted or bare, joined with `#` concatenation."""
        parts = []
        while True:
            self.skip_ws()
            c = self.peek()
            if c == "{":
                self.i += 1
                parts.append(self.read_until("}"))
            elif c == '"':
                self.i += 1
                parts.append(self.read_until('"'))
            else:
                m = _BARE.match(self.s, self.i)
                if not m:
                    break
                parts.append(m.group(0))
                self.i = m.end()
            self.skip_ws()
            if self.peek() != "#":
                break
            self.i += 1
        return "".join(parts)


def parse_bibtex(text: str) -> list[BibEntry]:
    """Parse every entry in `text`. Malformed entries are skipped, not fatal."""
    entries: list[BibEntry] = []
    for m in re.finditer(r"@\s*([A-Za-z]+)\s*([{(])", text):
        entry_type = m.group(1).lower()
        if entry_type in _SKIP_TYPES:
            continue
        close = "}" if m.group(2) == "{" else ")"
        key_m = _KEY.match(text, m.end())
        if not key_m:
            continue
        sc = _Scanner(text, key_m.end())
        fields: dict[str, str] = {}
        try:
            while True:
                sc.skip_ws()
                if sc.peek() in ("", close):
                    break
                name_m = _FIELD_NAME.match(text, sc.i)
                if not name_m:
                    break
                sc.i = name_m.end()
                fields[name_m.group(1).lower()] = sc.read_value()
                sc.skip_ws()
                if sc.peek() == ",":
                    sc.i += 1
        except ValueError:
            continue
        entries.append(_to_entry(key_m.group(1), entry_type, fields))
    return entries


def _to_entry(key: str, entry_type: str, raw: dict[str, str]) -> BibEntry:
    clean = {k: latex_to_unicode(v) for k, v in raw.items()}
    year_m = re.search(r"(19|20)\d{2}", clean.get("year") or clean.get("date") or "")
    venue = clean.get("journal") or clean.get("booktitle") or clean.get("publisher")
    if not venue and clean.get("archiveprefix", "").lower() == "arxiv":
        venue = "arXiv"
    return BibEntry(
        key=key,
        entry_type=entry_type,
        title=clean.get("title") or None,
        authors=_split_authors(raw["author"]) if raw.get("author") else (),
        year=int(year_m.group(0)) if year_m else None,
        venue=venue or None,
        doi=normalize_doi(clean.get("doi")),
        fields=clean,
    )


def parse_bibtex_file(path: Path) -> list[BibEntry]:
    return parse_bibtex(path.read_text(encoding="utf-8", errors="replace"))


def find_doi(text: str) -> str | None:
    """First DOI-looking string in a document's text (e.g. its first page)."""
    m = _DOI.search(text)
    return normalize_doi(m.group(1)) if m else None


@dataclass(frozen=True)
class DocCandidate:
    """What matching needs to know about an ingested document."""

    doc_id: str
    title: str
    doi: str | None = None


@dataclass
class LinkResult:
    links: dict[str, BibEntry] = field(default_factory=dict)  # doc_id -> entry
    how: dict[str, str] = field(default_factory=dict)  # doc_id -> "doi" | "title" | "close"
    unmatched: list[BibEntry] = field(default_factory=list)


def link_entries(entries: Iterable[BibEntry], docs: Iterable[DocCandidate]) -> LinkResult:
    """Match each entry to at most one document and each document to at most one entry.

    Order of preference: exact DOI, exact normalised title, then the closest title with a
    similarity ratio of at least 0.92. Titles shorter than 12 characters never close-match.
    """
    candidates = list(docs)
    by_doi = {d.doi: d for d in candidates if d.doi}
    by_title: dict[str, DocCandidate] = {}
    for d in candidates:
        by_title.setdefault(normalize_title(d.title), d)
    result = LinkResult()

    def take(doc: DocCandidate, entry: BibEntry, how: str) -> bool:
        if doc.doc_id in result.links:
            return False
        result.links[doc.doc_id] = entry
        result.how[doc.doc_id] = how
        return True

    pending: list[BibEntry] = []
    for e in entries:
        if e.doi and e.doi in by_doi and take(by_doi[e.doi], e, "doi"):
            continue
        norm = normalize_title(e.title) if e.title else ""
        if norm and norm in by_title and take(by_title[norm], e, "title"):
            continue
        pending.append(e)

    for e in pending:
        norm = normalize_title(e.title) if e.title else ""
        if len(norm) >= _MIN_TITLE_CHARS:
            free = [t for t, d in by_title.items() if d.doc_id not in result.links]
            close = difflib.get_close_matches(norm, free, n=1, cutoff=_CLOSE_MATCH)
            if close and take(by_title[close[0]], e, "close"):
                continue
        result.unmatched.append(e)
    return result
