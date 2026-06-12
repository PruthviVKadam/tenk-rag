# 10-K RAG Analyst — CLAUDE.md
RAG over SEC 10-K filings: Item-aware chunking → ChromaDB (ONNX all-MiniLM-L6-v2) → grounded, cited answers in a Gradio UI. Python 3.11+.

## Commands
- Setup: pip install -r requirements-dev.txt; cp .env.example .env (optional GROQ_API_KEY)
- Ingest: python ingest.py [--tickers AAPL MSFT JPM]  (downloads via sec-edgar-downloader, chunks by Item, embeds, persists to chroma/)
- Run: python app.py  (Gradio on :7860; builds the index on first run if missing)
- Eval: python eval.py  (retrieval metrics over eval/qa_set.jsonl → eval/results.md)
- Test: python -m pytest

## Structure
- chunking.py (HTML → Item sections → chunks) · ingest.py · retrieval.py · generator.py · app.py · eval.py
- chroma/ and filings/ are .gitignored (rebuilt by ingest); eval/results.md and eval/qa_set.jsonl ARE committed

## Embeddings & generation
- Embeddings: ChromaDB's built-in ONNX all-MiniLM-L6-v2 — no sentence-transformers/torch (keeps Py3.14 + image lean).
- Generation: Groq (OpenAI-compatible) when GROQ_API_KEY is set, else an extractive cited fallback so the app always works.

## Rules
- Generation prompt must instruct: answer ONLY from retrieved context; refuse if context is insufficient; cite the Item for every claim. UI always shows retrieved chunks beside the answer.
- API keys only via .env — never in code or git history.
- Eval numbers in README must be copy-pasted from eval/results.md (committed, reproducible). Never quote a score eval.py didn't produce. RAGAS faithfulness/relevancy require an LLM key and are NOT published unless actually run.
- SEC politeness: keep the descriptive User-Agent; download sequentially, don't parallelize.
