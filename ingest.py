"""Download 10-K filings, chunk them by Item, and embed into a persistent Chroma store.

Run:  python ingest.py                 # default tickers (config.TICKERS)
      python ingest.py --tickers AAPL  # a subset

Embeddings use Chroma's built-in ONNX all-MiniLM-L6-v2 — no API key, no torch.
SEC downloads are sequential with a descriptive User-Agent (be polite to EDGAR).
"""

from __future__ import annotations

import argparse
import warnings

import chromadb
from bs4 import XMLParsedAsHTMLWarning
from sec_edgar_downloader import Downloader

import config
from chunking import chunk_filing

warnings.filterwarnings("ignore", category=XMLParsedAsHTMLWarning)


def download_latest_10k(ticker: str) -> str:
    """Download the most recent 10-K for `ticker` and return its primary HTML text."""
    downloader = Downloader(config.SEC_COMPANY, config.SEC_EMAIL, str(config.FILINGS_DIR))
    downloader.get("10-K", ticker, limit=1, download_details=True)
    base = config.FILINGS_DIR / "sec-edgar-filings" / ticker / "10-K"
    html_path = next(base.rglob("primary-document.html"))
    return html_path.read_text(encoding="utf-8", errors="ignore")


def build_index(tickers: list[str] | None = None, reset: bool = True) -> int:
    """(Re)build the Chroma collection for the given tickers. Returns total chunks."""
    tickers = tickers or config.TICKERS
    client = chromadb.PersistentClient(path=str(config.PERSIST_DIR))
    if reset:
        try:
            client.delete_collection(config.COLLECTION)
        except Exception:
            pass
    collection = client.get_or_create_collection(config.COLLECTION)

    total = 0
    for ticker in tickers:
        html = download_latest_10k(ticker)
        chunks = chunk_filing(html, ticker)
        if not chunks:
            print(f"  WARNING: no chunks parsed for {ticker}")
            continue
        collection.add(
            ids=[c["id"] for c in chunks],
            documents=[c["text"] for c in chunks],
            metadatas=[c["metadata"] for c in chunks],
        )
        total += len(chunks)
        print(f"  indexed {ticker}: {len(chunks)} chunks")

    print(f"Done. {total} chunks across {len(tickers)} filings -> {config.PERSIST_DIR}")
    return total


def index_exists() -> bool:
    """True if a non-empty collection is already persisted."""
    try:
        client = chromadb.PersistentClient(path=str(config.PERSIST_DIR))
        return client.get_collection(config.COLLECTION).count() > 0
    except Exception:
        return False


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Build the 10-K vector index.")
    parser.add_argument("--tickers", nargs="*", default=None, help="Tickers to index.")
    args = parser.parse_args()
    build_index(args.tickers)
