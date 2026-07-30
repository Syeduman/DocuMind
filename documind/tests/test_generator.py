import requests

from documind.chunking import Chunk
from documind.generator import extractive_answer, groq_answer
from documind.store import SearchResult


def _result(text: str, source: str, score: float = 0.5) -> SearchResult:
    return SearchResult(chunk=Chunk(id=0, text=text, source=source, chunk_index=0), score=score)


def test_extractive_answer_with_no_results_says_so():
    answer = extractive_answer("anything", [])
    assert "couldn't find" in answer.text.lower()
    assert answer.mode == "extractive"
    assert answer.sources == []


def test_extractive_answer_cites_every_source():
    results = [_result("vacation info", "benefits.txt"), _result("remote info", "remote.md")]
    answer = extractive_answer("vacation days?", results)

    assert "benefits.txt" in answer.text
    assert "remote.md" in answer.text
    assert answer.sources == ["benefits.txt", "remote.md"]


def test_groq_answer_falls_back_when_no_api_key(monkeypatch):
    monkeypatch.setattr("documind.generator.GROQ_API_KEY", None)
    results = [_result("vacation info", "benefits.txt")]

    answer = groq_answer("vacation days?", results, api_key=None)

    assert answer.mode == "extractive"


def test_groq_answer_falls_back_on_request_failure(monkeypatch):
    def _raise(*args, **kwargs):
        raise requests.RequestException("network is down")

    monkeypatch.setattr("documind.generator.requests.post", _raise)
    results = [_result("vacation info", "benefits.txt")]

    answer = groq_answer("vacation days?", results, api_key="fake-key")

    assert answer.mode == "extractive"


def test_groq_answer_uses_llm_response_on_success(monkeypatch):
    class FakeResponse:
        def raise_for_status(self):
            pass

        def json(self):
            return {"choices": [{"message": {"content": "You get 20 days per year."}}]}

    monkeypatch.setattr("documind.generator.requests.post", lambda *a, **k: FakeResponse())
    results = [_result("20 days of vacation", "benefits.txt")]

    answer = groq_answer("vacation days?", results, api_key="fake-key")

    assert answer.mode == "groq"
    assert "20 days" in answer.text
    assert answer.sources == ["benefits.txt"]


def test_groq_answer_with_no_results_falls_back_without_calling_api(monkeypatch):
    calls = []
    monkeypatch.setattr("documind.generator.requests.post", lambda *a, **k: calls.append(1))

    answer = groq_answer("anything", [], api_key="fake-key")

    assert answer.mode == "extractive"
    assert calls == []  # API should never be called when there's nothing to ground the answer in
