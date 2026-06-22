---
title: 10-K RAG Analyst
emoji: 📑
colorFrom: green
colorTo: gray
sdk: gradio
sdk_version: 6.18.0
app_file: app.py
pinned: false
---

# 📑 10-K RAG Analyst

Ask natural-language questions over real **SEC 10-K filings** and get answers that are
**grounded in retrieved sections and cite the Item** they came from — plus a published
**retrieval-evaluation** most demos skip.

**Live demo:** _deploy to Hugging Face Spaces — URL goes here (see "Deploy")._

---

## Problem → Approach → Result

- **Problem:** 10-Ks are long and dense. Useful Q&A over them must be **grounded** (no
  hallucination), **cited** (which section?), and **measurable** (how good is retrieval?).
- **Approach:** Download filings from SEC EDGAR, **chunk by Item** (Risk Factors, MD&A,
  Cybersecurity, …), embed with all-MiniLM-L6-v2 (ONNX), and retrieve top-k from ChromaDB.
  Answers are synthesized by an LLM (Groq) when a key is set, or returned **extractively with
  citations** otherwise. A labeled QA set drives a reproducible retrieval evaluation.
- **Result:** A usable RAG app where every answer shows its sources — and an eval tab that
  reports real numbers instead of vibes.

## Insights

- **Retrieval is the ceiling, not generation.** hit_rate@5 of 80% means **1 in 5 questions never even
  surfaces the right section** — no LLM can answer those correctly. Measuring retrieval (most demos
  don't) is what tells you where the system actually breaks.
- **Chunking strategy is domain-specific.** Item-level chunking works well for tech filings, but the
  misses cluster on **JPM** (a bank's content lives in Item 1A / financial-statement notes, not the
  narrow narrative Item) — one chunking scheme doesn't fit every corpus.
- **A grounded, cited, key-free fallback beats a flaky LLM.** Returning the retrieved passage with its
  Item citation is correct-by-construction; the LLM only *rephrases* it. Citations make even wrong
  answers auditable.

## Retrieval evaluation (copied from `eval/results.md`)

15 labeled questions across AAPL / MSFT / JPM, k = 5, embeddings all-MiniLM-L6-v2 (ONNX):

| Metric | Value |
| --- | --- |
| hit_rate@5 | 80.0% |
| recall@5 | 76.7% |
| MRR | 0.713 |
| mean top-1 distance | 0.874 |

**Honest limitation:** the misses are concentrated in **JPM** (cybersecurity, MD&A, legal),
where a bank's content often lives in **Item 1A** or the financial-statement notes rather than
the narrow narrative Item — a known weakness of Item-level chunking for financial institutions.
RAGAS faithfulness/answer-relevancy need an LLM key and are **not** published unless actually run.

## How it works

```
SEC EDGAR 10-K  ──►  chunk by Item  ──►  ONNX embed  ──►  ChromaDB
                                                              │
                  question ──►  top-k retrieve (by ticker) ◄──┘
                                     │
                       grounded prompt + cited context
                                     │
                 Groq LLM  (if GROQ_API_KEY)  ── or ──  extractive cited fallback
```

## Run locally

```bash
python -m venv .venv
.venv\Scripts\activate              # Windows  (source .venv/bin/activate on macOS/Linux)
pip install -r requirements-dev.txt
copy .env.example .env              # optional: add GROQ_API_KEY for synthesized answers
python ingest.py                    # downloads AAPL/MSFT/JPM 10-Ks, builds the index
python app.py                       # Gradio at http://localhost:7860
```

The first `app.py` run will build the index automatically if you skip `ingest.py`.

## Test & evaluate

```bash
python -m pytest        # 13 tests: chunker, retrieval, generator (no key needed)
python eval.py          # regenerates eval/results.md from the live index
```

Tests cover the Item-aware chunker (TOC vs. body detection), retrieval over a temporary index
with metadata + ticker filtering, and the grounding contract / extractive fallback.

## Deploy (free — Hugging Face Spaces, Gradio SDK)

1. Create a Space → SDK **Gradio** → push this repo.
2. Give the Space `README.md` this frontmatter so HF runs it:

   ```yaml
   ---
   title: 10-K RAG Analyst
   sdk: gradio
   app_file: app.py
   ---
   ```

3. (Optional) add `GROQ_API_KEY` as a Space secret for LLM synthesis.

On first launch the app downloads the filings and builds the index (one-time, ~1–2 min).

## Project layout

```text
chunking.py     # HTML -> Item sections -> overlapping chunks (pure, tested)
ingest.py       # download 10-Ks, chunk, embed, persist to chroma/
retrieval.py    # top-k retrieval with metadata (ticker/item/title/distance)
generator.py    # grounded prompt; Groq if key, else extractive cited answer
app.py          # Gradio UI: Ask tab + Evaluation tab
eval.py         # retrieval metrics over eval/qa_set.jsonl -> eval/results.md
eval/           # qa_set.jsonl (labeled) + results.md (committed, reproducible)
tests/          # pytest: chunking, retrieval, generator
```

## Stack

Python · ChromaDB (ONNX all-MiniLM-L6-v2) · sec-edgar-downloader · Gradio · Groq (optional). No torch.

---
_Educational demo over public SEC filings. Not investment advice. Answers may be incomplete —
always verify against the cited sections._
