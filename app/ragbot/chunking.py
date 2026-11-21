"""Structure-aware chunking for regulations, guidance and SOPs.

The original sample joined every PDF into one string and split it every 1,000
characters, which threw away the page, the section and the document. Citations
in a regulated setting have to point at a clause ("21 CFR 11.10(e)", "SOP-QA-014
section 5.3"), so here a chunk never crosses a section boundary and carries the
section heading and page span with it.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass

# Headings we recognise, most specific first.
_HEADING_PATTERNS = [
    # eCFR / Federal Register: "§ 211.192 Production record review."
    re.compile(r"^§\s*\d+\.\d+[a-z]?\b.*$"),
    # Markdown headings.
    re.compile(r"^#{1,6}\s+\S.*$"),
    # Numbered SOP / ICH-style headings: "5.3 Investigation", "4. Definitions".
    re.compile(r"^\d+(?:\.\d+){0,4}\.?\s+[A-Z][^\n]{1,90}$"),
    # "Subpart B—Electronic Records", "PART 11—ELECTRONIC RECORDS..."
    re.compile(r"^(?:Subpart\s+[A-Z]+|PART\s+\d+)\b.*$"),
]

MAX_CHARS = 1500
MIN_CHARS = 200


@dataclass(frozen=True)
class Page:
    number: int
    text: str


@dataclass(frozen=True)
class Chunk:
    chunk_id: str
    ordinal: int
    section: str
    page_start: int
    page_end: int
    content: str
    content_hash: str


def is_heading(line: str) -> bool:
    line = line.strip()
    if not line or len(line) > 160:
        return False
    return any(p.match(line) for p in _HEADING_PATTERNS)


def _clean_heading(line: str) -> str:
    return line.strip().lstrip("#").strip()


@dataclass
class _Section:
    heading: str
    paragraphs: list[tuple[int, str]]  # (page number, paragraph text)


def _flush(sections: list[_Section], page_no: int, para: list[str]) -> None:
    if para:
        sections[-1].paragraphs.append((page_no, " ".join(para).strip()))
        para.clear()


def _sections(pages: list[Page]) -> list[_Section]:
    sections: list[_Section] = [_Section(heading="(front matter)", paragraphs=[])]
    for page in pages:
        para: list[str] = []
        for raw in page.text.splitlines():
            line = raw.strip()
            if is_heading(line):
                _flush(sections, page.number, para)
                sections.append(_Section(heading=_clean_heading(line), paragraphs=[]))
            elif not line:
                _flush(sections, page.number, para)
            else:
                para.append(line)
        _flush(sections, page.number, para)
    return [s for s in sections if s.paragraphs]


def _split_long(text: str, limit: int) -> list[str]:
    """Split one oversized paragraph on sentence boundaries."""
    sentences = re.split(r"(?<=[.;:])\s+", text)
    out, buf = [], ""
    for s in sentences:
        if buf and len(buf) + len(s) + 1 > limit:
            out.append(buf)
            buf = s
        else:
            buf = f"{buf} {s}".strip()
    if buf:
        out.append(buf)
    # A single sentence longer than the limit is hard-wrapped as a last resort.
    return [piece[i : i + limit] for piece in out for i in range(0, len(piece), limit)]


def chunk_pages(pages: list[Page], doc_key: str, max_chars: int = MAX_CHARS) -> list[Chunk]:
    """Chunk a document. `doc_key` should identify the exact document version
    (for example its SHA-256) so chunk ids change when the content changes."""
    chunks: list[Chunk] = []
    for section in _sections(pages):
        groups: list[list[tuple[int, str]]] = [[]]
        size = 0
        for page_no, para in section.paragraphs:
            pieces = _split_long(para, max_chars) if len(para) > max_chars else [para]
            for piece in pieces:
                if groups[-1] and size + len(piece) > max_chars:
                    groups.append([])
                    size = 0
                groups[-1].append((page_no, piece))
                size += len(piece) + 2
        # Fold a short tail into the previous group so we don't index fragments.
        if len(groups) > 1 and sum(len(p) for _, p in groups[-1]) < MIN_CHARS:
            groups[-2].extend(groups.pop())
        for group in groups:
            body = "\n\n".join(p for _, p in group)
            content = f"{section.heading}\n\n{body}"
            ordinal = len(chunks)
            chunk_id = hashlib.sha256(f"{doc_key}:{ordinal}".encode()).hexdigest()[:20]
            chunks.append(
                Chunk(
                    chunk_id=chunk_id,
                    ordinal=ordinal,
                    section=section.heading,
                    page_start=min(p for p, _ in group),
                    page_end=max(p for p, _ in group),
                    content=content,
                    content_hash=hashlib.sha256(content.encode()).hexdigest(),
                )
            )
    return chunks
