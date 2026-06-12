"""Shared configuration for the 10-K RAG Analyst."""

from pathlib import Path

ROOT = Path(__file__).parent

PERSIST_DIR = ROOT / "chroma"          # Chroma vector store (gitignored)
FILINGS_DIR = ROOT / "filings"         # downloaded SEC filings (gitignored)
COLLECTION = "filings"

# Pre-indexed companies (2 tech + 1 bank for a finance angle).
TICKERS = ["AAPL", "MSFT", "JPM"]

# SEC requires a descriptive User-Agent (company + contact email).
SEC_COMPANY = "PortfolioDemo"
SEC_EMAIL = "pruthvivkadam@gmail.com"

# Generation (optional). Set GROQ_API_KEY in .env to enable LLM synthesis.
GROQ_MODEL = "llama-3.1-8b-instant"
