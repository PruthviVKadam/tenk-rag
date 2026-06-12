"""Tests for the Item-aware chunker (no network, no vector store)."""

from chunking import chunk_filing, chunk_text, extract_text, split_into_items


def test_extract_text_strips_tags_and_collapses_whitespace():
    html = "<html><body><p>Hello&nbsp;&nbsp; world</p><div>foo\n\n  bar</div></body></html>"
    assert extract_text(html) == "Hello world foo bar"


def _synthetic_filing() -> str:
    # A table of contents (headers close together) followed by real bodies (long).
    toc = "Item 1. Business 1 Item 1A. Risk Factors 5 Item 7. MD and A 20 "
    body_1 = "Item 1. Business " + "The company designs and sells devices. " * 20
    body_1a = "Item 1A. Risk Factors " + "We face intense competition and supply risk. " * 40
    body_7 = "Item 7. MD and A " + "Revenue increased versus the prior year. " * 30
    return toc + body_1 + body_1a + body_7


def test_split_picks_body_over_toc():
    sections = split_into_items(_synthetic_filing())
    by_item = {s["item"]: s for s in sections}
    assert set(by_item) == {"1", "1A", "7"}
    # Bodies are long; the one-line TOC entries must not be selected.
    for s in sections:
        assert len(s["text"]) > 400
    # Titles come from the ITEMS map, not the raw text.
    assert by_item["1A"]["title"] == "Risk Factors"


def test_chunk_text_respects_size_and_overlaps():
    text = " ".join(f"word{i}" for i in range(500))
    chunks = chunk_text(text, size=200, overlap=40)
    assert len(chunks) > 1
    # consecutive chunks share some trailing/leading words (overlap)
    first_tail = set(chunks[0].split()[-5:])
    second_head = set(chunks[1].split()[:5])
    assert first_tail & second_head


def test_chunk_text_rejects_bad_overlap():
    import pytest

    with pytest.raises(ValueError):
        chunk_text("a b c", size=10, overlap=10)


def test_chunk_filing_ids_and_metadata():
    chunks = chunk_filing(f"<html><body>{_synthetic_filing()}</body></html>", "AAPL")
    assert chunks, "expected at least one chunk"
    sample = chunks[0]
    assert sample["id"].startswith("AAPL:")
    meta = sample["metadata"]
    assert meta["ticker"] == "AAPL"
    assert meta["item"] in {"1", "1A", "7"}
    assert set(meta) == {"ticker", "item", "title", "chunk_index"}
