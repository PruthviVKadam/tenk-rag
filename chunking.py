"""Parse a 10-K HTML filing into Item sections and overlapping text chunks.

Pure functions (HTML/text in, chunk dicts out) so the parsing is unit-testable
without touching the network or a vector store.

Section detection: SEC 10-Ks repeat every "Item N." header in the table of
contents AND at the real section body (plus occasional cross-references). For each
item we keep the occurrence with the most following text before the next header —
that is the actual section, not the one-line TOC entry.
"""

from __future__ import annotations

import re

from bs4 import BeautifulSoup

# Substantive narrative items worth indexing (skip pure financial-statement tables).
ITEMS: dict[str, str] = {
    "1": "Business",
    "1A": "Risk Factors",
    "1C": "Cybersecurity",
    "3": "Legal Proceedings",
    "7": "Management's Discussion and Analysis",
    "7A": "Quantitative and Qualitative Disclosures About Market Risk",
}

_HEADER_RE = re.compile(r"Item\s+(\d+[A-Z]?)\s*\.", re.IGNORECASE)
_MIN_SECTION_CHARS = 400  # a real section body is much longer than a TOC line


def extract_text(html: str) -> str:
    """HTML -> normalized plain text (whitespace collapsed, NBSPs removed)."""
    soup = BeautifulSoup(html, "lxml")
    text = soup.get_text(" ", strip=True)
    text = text.replace("\xa0", " ").replace("’", "'").replace("“", '"').replace("”", '"')
    return re.sub(r"\s+", " ", text).strip()


def split_into_items(text: str, items: dict[str, str] = ITEMS) -> list[dict]:
    """Return [{item, title, text}] for each wanted item, body only (TOC skipped).

    A section is bounded by the NEXT Item header of any kind, so e.g. Item 7A stops
    where Item 8 begins instead of running to the end of the filing.
    """
    headers = [(m.start(), m.group(1).upper()) for m in _HEADER_RE.finditer(text)]

    # For each wanted item, choose the occurrence with the largest gap to the next
    # header (the real body), recording its index in the header list.
    best: dict[str, tuple[int, int, int]] = {}  # code -> (pos, span, header_index)
    for i, (pos, code) in enumerate(headers):
        if code not in items:
            continue
        nxt = headers[i + 1][0] if i + 1 < len(headers) else len(text)
        span = nxt - pos
        if code not in best or span > best[code][1]:
            best[code] = (pos, span, i)

    sections = []
    for code, (pos, _span, i) in best.items():
        end = headers[i + 1][0] if i + 1 < len(headers) else len(text)
        body = text[pos:end].strip()
        if len(body) >= _MIN_SECTION_CHARS:
            sections.append((pos, {"item": code, "title": items[code], "text": body}))

    sections.sort(key=lambda pair: pair[0])
    return [section for _, section in sections]


def chunk_text(text: str, size: int = 1100, overlap: int = 150) -> list[str]:
    """Split text into ~`size`-char chunks with `overlap`, breaking on whitespace."""
    if size <= overlap:
        raise ValueError("size must be greater than overlap.")
    words = text.split(" ")
    chunks, current, length = [], [], 0
    for word in words:
        current.append(word)
        length += len(word) + 1
        if length >= size:
            chunks.append(" ".join(current))
            # carry overlap chars from the tail into the next chunk
            tail, t_len = [], 0
            for w in reversed(current):
                if t_len >= overlap:
                    break
                tail.insert(0, w)
                t_len += len(w) + 1
            current, length = tail, t_len
    if current and (not chunks or " ".join(current) != chunks[-1]):
        chunks.append(" ".join(current))
    return chunks


def chunk_filing(html: str, ticker: str, items: dict[str, str] = ITEMS) -> list[dict]:
    """Full pipeline: HTML -> per-item chunks with ids and metadata."""
    text = extract_text(html)
    out: list[dict] = []
    for section in split_into_items(text, items):
        for i, piece in enumerate(chunk_text(section["text"])):
            out.append(
                {
                    "id": f"{ticker}:{section['item']}:{i}",
                    "text": piece,
                    "metadata": {
                        "ticker": ticker,
                        "item": section["item"],
                        "title": section["title"],
                        "chunk_index": i,
                    },
                }
            )
    return out
