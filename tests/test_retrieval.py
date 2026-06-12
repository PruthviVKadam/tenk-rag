"""Tests for Retriever against a small temporary Chroma index (real ONNX embeddings)."""

import chromadb
import pytest

from retrieval import Retriever

COLLECTION = "filings"


@pytest.fixture(scope="module")
def index(tmp_path_factory):
    path = tmp_path_factory.mktemp("chroma")
    client = chromadb.PersistentClient(path=str(path))
    col = client.get_or_create_collection(COLLECTION)
    col.add(
        ids=["AAA:1A:0", "AAA:7:0", "BBB:1A:0"],
        documents=[
            "We face significant competition and cybersecurity risk factors.",
            "Revenue grew and operating margins improved during the year.",
            "Our bank is exposed to credit and market risk from counterparties.",
        ],
        metadatas=[
            {"ticker": "AAA", "item": "1A", "title": "Risk Factors", "chunk_index": 0},
            {"ticker": "AAA", "item": "7", "title": "MD&A", "chunk_index": 0},
            {"ticker": "BBB", "item": "1A", "title": "Risk Factors", "chunk_index": 0},
        ],
    )
    return str(path)


def test_tickers_lists_all(index):
    r = Retriever(persist_dir=index, collection=COLLECTION)
    assert r.tickers() == ["AAA", "BBB"]


def test_retrieve_returns_hits_with_metadata(index):
    r = Retriever(persist_dir=index, collection=COLLECTION)
    hits = r.retrieve("What are the main risk factors?", k=2)
    assert hits
    top = hits[0]
    assert top.item and top.ticker and top.title
    assert 0.0 <= top.distance
    assert "Item" in top.citation()


def test_ticker_filter_scopes_results(index):
    r = Retriever(persist_dir=index, collection=COLLECTION)
    hits = r.retrieve("risk", ticker="BBB", k=5)
    assert hits
    assert all(h.ticker == "BBB" for h in hits)


def test_risk_question_ranks_risk_section_first(index):
    r = Retriever(persist_dir=index, collection=COLLECTION)
    hits = r.retrieve("competition and cybersecurity risks", ticker="AAA", k=2)
    assert hits[0].item == "1A"
