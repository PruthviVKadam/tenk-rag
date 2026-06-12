"""Grounded answer generation over retrieved 10-K chunks.

Two modes:
  - LLM synthesis via Groq when GROQ_API_KEY is set (OpenAI-compatible endpoint).
  - A key-free EXTRACTIVE fallback that always works: it quotes the most relevant
    retrieved sentences with citations. This keeps the app fully functional offline
    and makes the "grounded, cited, refuse-if-unsupported" contract testable.

The grounding contract (enforced in the prompt and reflected by the fallback):
answer ONLY from retrieved context, cite Item for every claim, refuse if the context
does not contain the answer.
"""

from __future__ import annotations

import os
import re

import config
from retrieval import Hit

SYSTEM_PROMPT = (
    "You are a financial-filings analyst. Answer the user's question USING ONLY the "
    "provided 10-K excerpts. Cite the Item number in brackets (e.g. [Item 1A]) for every "
    "claim. If the excerpts do not contain the answer, say you cannot answer from the "
    "provided filing. Do not use outside knowledge."
)

_SENTENCE_RE = re.compile(r"(?<=[.!?])\s+")


def build_prompt(question: str, hits: list[Hit]) -> str:
    """Assemble the user prompt with numbered, cited context blocks."""
    blocks = []
    for i, h in enumerate(hits, 1):
        blocks.append(f"[{i}] ({h.citation()})\n{h.text}")
    context = "\n\n".join(blocks)
    return (
        f"Question: {question}\n\n"
        f"10-K excerpts:\n{context}\n\n"
        "Answer using only the excerpts above, citing the Item for each claim."
    )


def _keyword_overlap(question: str, sentence: str) -> int:
    q = {w for w in re.findall(r"[a-z]{4,}", question.lower())}
    s = {w for w in re.findall(r"[a-z]{4,}", sentence.lower())}
    return len(q & s)


def extractive_answer(question: str, hits: list[Hit], max_sentences: int = 3) -> str:
    """Quote the retrieved sentences most relevant to the question, with citations."""
    if not hits:
        return "I cannot answer this from the indexed filing — no relevant section was found."

    scored = []
    for h in hits:
        for sent in _SENTENCE_RE.split(h.text):
            sent = sent.strip()
            if len(sent) < 40:
                continue
            scored.append((_keyword_overlap(question, sent), h, sent))
    scored.sort(key=lambda t: t[0], reverse=True)

    picked = [(h, s) for score, h, s in scored if score > 0][:max_sentences]
    if not picked:
        # Fall back to the lead sentence of the top hit.
        top = hits[0]
        lead = _SENTENCE_RE.split(top.text)[0].strip()
        picked = [(top, lead)]

    lines = [f"- {sent} [Item {h.item}]" for h, sent in picked]
    return (
        "**Extractive answer** (most relevant passages from the filing — set "
        "`GROQ_API_KEY` for synthesized prose):\n\n" + "\n".join(lines)
    )


def _groq_answer(question: str, hits: list[Hit], api_key: str) -> str:
    import httpx

    resp = httpx.post(
        "https://api.groq.com/openai/v1/chat/completions",
        headers={"Authorization": f"Bearer {api_key}"},
        json={
            "model": config.GROQ_MODEL,
            "temperature": 0.0,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": build_prompt(question, hits)},
            ],
        },
        timeout=30,
    )
    resp.raise_for_status()
    return resp.json()["choices"][0]["message"]["content"].strip()


def generate(question: str, hits: list[Hit]) -> dict:
    """Return {answer, mode}. Uses Groq if a key is set, else the extractive fallback."""
    api_key = os.getenv("GROQ_API_KEY")
    if api_key:
        try:
            return {"answer": _groq_answer(question, hits, api_key), "mode": "groq"}
        except Exception as exc:  # network/key/quota issues -> graceful degrade
            fallback = extractive_answer(question, hits)
            return {"answer": f"{fallback}\n\n_(LLM unavailable: {exc})_", "mode": "fallback"}
    return {"answer": extractive_answer(question, hits), "mode": "extractive"}
