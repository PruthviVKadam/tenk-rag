"""10-K RAG Analyst — Gradio UI.

Pick a company, ask a question, and get a grounded answer with the cited 10-K
excerpts shown beside it. An Evaluation tab shows the retrieval metrics produced by
eval.py. Generation uses Groq when GROQ_API_KEY is set, otherwise an extractive,
cited fallback so the app is fully usable with no key.

Run locally:  python app.py   (after `python ingest.py`)
"""

from __future__ import annotations

import os
from pathlib import Path

import gradio as gr
from dotenv import load_dotenv

import config
import ingest
from generator import generate
from retrieval import Retriever

load_dotenv()

_retriever: Retriever | None = None


def get_retriever() -> Retriever:
    """Lazy-load the retriever, building the index on first use if needed."""
    global _retriever
    if _retriever is None:
        if not ingest.index_exists():
            print("No index found — building it (first run downloads filings from SEC)…")
            ingest.build_index()
        _retriever = Retriever()
    return _retriever


def _sources_markdown(hits) -> str:
    lines = ["### Retrieved sources"]
    for i, h in enumerate(hits, 1):
        snippet = h.text[:320].strip()
        lines.append(
            f"**{i}. {h.citation()}** · _distance {h.distance:.2f}_\n\n> {snippet}…"
        )
    return "\n\n".join(lines)


def ask(ticker: str, question: str):
    question = (question or "").strip()
    if not question:
        return "Enter a question above.", ""
    retriever = get_retriever()
    hits = retriever.retrieve(question, ticker=ticker, k=5)
    if not hits:
        return f"No relevant section found in {ticker}'s filing.", ""
    result = generate(question, hits)
    answer = f"{result['answer']}\n\n_Answer mode: **{result['mode']}**_"
    return answer, _sources_markdown(hits)


def _eval_markdown() -> str:
    path = Path(config.ROOT) / "eval" / "results.md"
    if path.exists():
        return path.read_text(encoding="utf-8")
    return "_No evaluation results yet. Run `python eval.py` to generate them._"


EXAMPLES = [
    ["AAPL", "What are the most significant risk factors?"],
    ["JPM", "How does the company manage credit and market risk?"],
    ["MSFT", "What does the company disclose about cybersecurity?"],
    ["AAPL", "What drove the change in revenue this year?"],
]


THEME = gr.themes.Soft(
    primary_hue="amber",
    secondary_hue="amber",
    neutral_hue="slate",
    font=[gr.themes.GoogleFont("Space Grotesk"), "system-ui", "sans-serif"],
)
CSS = """
footer {display: none !important;}
.gradio-container {max-width: 1080px !important; margin: 0 auto !important;}
h1, h2, h3 {letter-spacing: -0.02em;}
"""


def build_demo() -> gr.Blocks:
    tickers = config.TICKERS
    with gr.Blocks(title="10-K RAG Analyst", theme=THEME, css=CSS) as demo:
        gr.Markdown(
            "# 📑 10-K RAG Analyst\n"
            "Ask questions over real SEC 10-K filings. Answers are grounded in retrieved "
            "sections and **cite the Item** they come from."
        )
        with gr.Tab("Ask"):
            with gr.Row():
                ticker = gr.Dropdown(tickers, value=tickers[0], label="Company", scale=1)
                question = gr.Textbox(label="Question", scale=4, placeholder="e.g. What are the main risk factors?")
            ask_btn = gr.Button("Ask", variant="primary")
            with gr.Row():
                answer = gr.Markdown(label="Answer")
                sources = gr.Markdown(label="Sources")
            gr.Examples(EXAMPLES, inputs=[ticker, question])
            ask_btn.click(ask, inputs=[ticker, question], outputs=[answer, sources])
            question.submit(ask, inputs=[ticker, question], outputs=[answer, sources])
        with gr.Tab("Evaluation"):
            gr.Markdown(_eval_markdown())
        gr.Markdown(
            "---\n_Educational demo over public SEC filings. Not investment advice. "
            "Answers may be incomplete — always check the cited sections._"
        )
    return demo


demo = build_demo()

if __name__ == "__main__":
    demo.launch(
        server_name="0.0.0.0",
        server_port=int(os.getenv("PORT", "7860")),
    )
