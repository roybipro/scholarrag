"""Plain-text inputs: Markdown, LaTeX and .txt (FR-7).

These formats have no pages, so the whole file is returned as page 1. Markup is reduced to
plain text with heading lines kept on their own line, so `sections.detect_sections` and the
chunker treat them like PDF text. LaTeX `\\section` commands become numbered headings
("2 Method", "2.1 Data") because the section detector relies on numbering for headings it
does not know by name.
"""

from __future__ import annotations

import re
from pathlib import Path

from scholarrag.ingest.pdf import ExtractedPDF, clean_text

TEXT_SUFFIXES = (".md", ".markdown", ".txt", ".tex")

_YEAR = re.compile(r"\b(19|20)\d{2}\b")


def _read(path: Path) -> str:
    return path.read_text(encoding="utf-8", errors="replace").replace("\r\n", "\n")


# --- Markdown ----------------------------------------------------------------------------

_FRONT_MATTER = re.compile(r"\A---\n(.*?)\n(?:---|\.\.\.)\n", re.S)
_MD_HEADING = re.compile(r"^(#{1,6})\s+(.*?)(?:\s+#+)?\s*$", re.M)  # "C#" keeps its #
# Bounded lengths keep a hostile line of "[" or "<" from making these regexes quadratic.
_MD_URL = r"\((?:[^()\n]|\([^()\n]{0,200}\)){0,2000}\)"  # one level of (...) in a URL
_MD_IMAGE = re.compile(r"!\[([^\[\]\n]{0,500})\]" + _MD_URL)
_MD_LINK = re.compile(r"\[([^\[\]\n]{1,500})\]" + _MD_URL)
_MD_EMPHASIS = re.compile(r"(\*\*|\*|`)(?=\S)(.{1,1000}?)(?<=\S)\1")
# Underscore emphasis only at word edges, so foo_bar_baz stays intact.
_MD_UNDERSCORE = re.compile(r"(?<!\w)(__|_)(?=\S)(.{1,1000}?)(?<=\S)\1(?!\w)")
_MD_FENCED_BLOCK = re.compile(r"^(```|~~~)[^\n]*\n(.*?)^\1[^\n]*$", re.M | re.S)
_FENCE_SLOT = re.compile(r"\x00(\d+)\x00")
_MD_FENCE = re.compile(r"^(```|~~~).*$", re.M)
_MD_HTML = re.compile(r"<[^<>\n]{1,500}>")


def _front_matter(text: str) -> tuple[dict[str, str], str]:
    m = _FRONT_MATTER.match(text)
    if not m:
        return {}, text
    meta: dict[str, str] = {}
    for line in m.group(1).splitlines():
        key, sep, value = line.partition(":")
        if sep:
            meta[key.strip().lower()] = value.strip().strip("\"'")
    return meta, text[m.end():]


def markdown_to_text(text: str) -> tuple[str, str | None, int | None]:
    """Return (plain text, title, year). Title: front matter, else the first `#` heading."""
    meta, body = _front_matter(text)
    title = meta.get("title") or None
    year_src = meta.get("year") or meta.get("date") or ""
    m = _YEAR.search(year_src)
    year = int(m.group(0)) if m else None
    # Code blocks are kept verbatim and never read as headings ("# comment" in a shell block).
    blocks: list[str] = []

    def stash(m: re.Match[str]) -> str:
        blocks.append(m.group(2))
        return f"\x00{len(blocks) - 1}\x00"

    body = _MD_FENCED_BLOCK.sub(stash, body)
    if title is None:
        h = _MD_HEADING.search(body)
        if h and len(h.group(1)) == 1:
            title = h.group(2).strip()
    body = _MD_FENCE.sub("", body)
    body = _MD_HEADING.sub(lambda h: f"\n{h.group(2)}\n", body)
    body = _MD_IMAGE.sub(r"\1", body)
    body = _MD_LINK.sub(r"\1", body)
    body = _MD_EMPHASIS.sub(r"\2", body)
    body = _MD_UNDERSCORE.sub(r"\2", body)
    body = _MD_HTML.sub("", body)
    body = _FENCE_SLOT.sub(lambda m: blocks[int(m.group(1))], body)
    return body, title, year


# --- LaTeX -------------------------------------------------------------------------------

_TEX_COMMENT = re.compile(r"(?<!\\)%.*$", re.M)
_TEX_TITLE = re.compile(r"\\title(?:\[[^\]]*\])?\{((?:[^{}]|\{[^{}]*\})*)\}", re.S)
_TEX_DATE = re.compile(r"\\date\{([^}]*)\}")
_TEX_BEGIN_DOC = re.compile(r"\\begin\{document\}")
_TEX_SECTION = re.compile(
    r"\\(section|subsection|subsubsection)(\*?)(?:\[[^\]]*\])?\{((?:[^{}]|\{[^{}]*\})*)\}"
)
_TEX_APPENDIX = re.compile(r"\\appendix\b")
_TEX_ABSTRACT = re.compile(r"\\begin\{abstract\}")
_TEX_DROP_ARG = re.compile(
    r"[ \t]*~?\\(cite[a-z]*|ref|eqref|autoref|cref|Cref|label|bibliographystyle|bibliography|"
    r"includegraphics|input|include|usepackage|documentclass|vspace|hspace)\*?"
    r"(?:\[[^\]]*\])*\{[^}]*\}"
)
_TEX_ENV = re.compile(r"\\(begin|end)\{[^}]*\}(?:\[[^\]]*\])?")
_TEX_KEEP_ARG = re.compile(r"\\[a-zA-Z]+\*?(?:\[[^\]]*\])?\{([^{}]*)\}")
_TEX_BARE = re.compile(r"\\[a-zA-Z]+\*?")
_TEX_ESCAPES = {r"\%": "%", r"\&": "&", r"\_": "_", r"\#": "#", r"\$": "$", "~": " ",
                "``": '"', "''": '"', r"\\": "\n"}


def _strip_inline(text: str) -> str:
    text = text.replace("\\\\", "\n")  # line break first, so "a\\\\b" keeps the b
    text = _TEX_DROP_ARG.sub("", text)
    # Unwrap nested formatting (\textbf{\emph{x}}) from the inside out.
    for _ in range(5):
        new = _TEX_KEEP_ARG.sub(r"\1", text)
        if new == text:
            break
        text = new
    text = _TEX_BARE.sub("", text)
    for src, dst in _TEX_ESCAPES.items():
        text = text.replace(src, dst)
    return text.replace("{", "").replace("}", "")


def latex_to_text(text: str) -> tuple[str, str | None, int | None]:
    """Return (plain text, title, year). Preamble is dropped; sections become numbered lines."""
    text = _TEX_COMMENT.sub("", text)
    tm = _TEX_TITLE.search(text)
    title = " ".join(_strip_inline(tm.group(1)).split()) if tm else None
    dm = _TEX_DATE.search(text)
    ym = _YEAR.search(dm.group(1)) if dm else None
    year = int(ym.group(0)) if ym else None

    begin = _TEX_BEGIN_DOC.search(text)
    body = text[begin.end():] if begin else text
    body = _TEX_ABSTRACT.sub("\nAbstract\n", body)

    def number_sections(part: str, lettered: bool) -> str:
        counters = [0, 0, 0]

        def heading(m: re.Match[str]) -> str:
            level = ("section", "subsection", "subsubsection").index(m.group(1))
            name = " ".join(_strip_inline(m.group(3)).split())
            if m.group(2):  # starred: unnumbered
                return f"\n{name}\n"
            counters[level] += 1
            counters[level + 1:] = [0] * (2 - level)
            top = chr(ord("A") + counters[0] - 1) if lettered else str(counters[0])
            num = ".".join([top, *(str(c) for c in counters[1:level + 1])])
            return f"\n{num} {name}\n"

        return _TEX_SECTION.sub(heading, part)

    # After \appendix, sections restart and are lettered (A, A.1, B, ...).
    m = _TEX_APPENDIX.search(body)
    if m:
        body = (number_sections(body[:m.start()], lettered=False) + "\n"
                + number_sections(body[m.end():], lettered=True))
    else:
        body = number_sections(body, lettered=False)
    body = _TEX_ENV.sub("\n", body)
    return _strip_inline(body), title, year


# --- Entry point -------------------------------------------------------------------------


def extract_text_file(path: Path) -> ExtractedPDF:
    """Extract a .md / .txt / .tex file as a single page."""
    raw = _read(path)
    suffix = path.suffix.lower()
    title: str | None = None
    year: int | None = None
    if suffix in (".md", ".markdown"):
        raw, title, year = markdown_to_text(raw)
    elif suffix == ".tex":
        raw, title, year = latex_to_text(raw)
    text = clean_text(raw)
    if title is None:
        first = next((ln.strip() for ln in text.splitlines() if ln.strip()), "")
        title = first if 10 <= len(first) <= 200 else path.stem
    return ExtractedPDF(title=title, pages=[text], year=year)
