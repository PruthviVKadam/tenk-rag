"""Tests for the grounding prompt and the key-free extractive fallback."""

from generator import build_prompt, extractive_answer, generate
from retrieval import Hit


def _hits():
    return [
        Hit(
            text="The company faces intense competition. Supply chain disruption is a material risk.",
            ticker="AAPL", item="1A", title="Risk Factors", chunk_index=0, distance=0.8,
        ),
        Hit(
            text="Revenue increased 5% driven by services. Operating margin expanded.",
            ticker="AAPL", item="7", title="Management's Discussion and Analysis", chunk_index=2, distance=0.9,
        ),
    ]


def test_build_prompt_states_grounding_contract_and_citations():
    prompt = build_prompt("What are the risks?", _hits())
    assert "What are the risks?" in prompt
    assert "Item 1A" in prompt              # citation of the source item
    assert "only" in prompt.lower()         # answer-only-from-context instruction


def test_extractive_answer_cites_items_and_is_grounded():
    ans = extractive_answer("What are the competition and supply risks?", _hits())
    assert "[Item 1A]" in ans
    assert len(ans) > 0


def test_extractive_answer_handles_no_hits():
    ans = extractive_answer("anything", [])
    assert "cannot answer" in ans.lower()


def test_generate_without_key_uses_extractive(monkeypatch):
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    out = generate("What are the risks?", _hits())
    assert out["mode"] == "extractive"
    assert out["answer"]
