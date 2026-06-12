"""Top-k retrieval over the persisted Chroma collection."""

from __future__ import annotations

from dataclasses import dataclass

import chromadb

import config


@dataclass(frozen=True)
class Hit:
    text: str
    ticker: str
    item: str
    title: str
    chunk_index: int
    distance: float

    def citation(self) -> str:
        return f"{self.ticker} · Item {self.item} ({self.title})"


class Retriever:
    def __init__(self, persist_dir=None, collection=None):
        client = chromadb.PersistentClient(path=str(persist_dir or config.PERSIST_DIR))
        self.collection = client.get_collection(collection or config.COLLECTION)

    def tickers(self) -> list[str]:
        metas = self.collection.get(include=["metadatas"])["metadatas"]
        return sorted({m["ticker"] for m in metas})

    def retrieve(self, question: str, ticker: str | None = None, k: int = 5) -> list[Hit]:
        where = {"ticker": ticker} if ticker else None
        res = self.collection.query(query_texts=[question], n_results=k, where=where)
        hits: list[Hit] = []
        for doc, meta, dist in zip(res["documents"][0], res["metadatas"][0], res["distances"][0]):
            hits.append(
                Hit(
                    text=doc,
                    ticker=meta["ticker"],
                    item=meta["item"],
                    title=meta["title"],
                    chunk_index=meta["chunk_index"],
                    distance=float(dist),
                )
            )
        return hits
