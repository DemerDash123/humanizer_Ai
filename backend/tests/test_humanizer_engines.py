"""Local/cloud humanizer engines: provider construction, Ollama native API, Groq settings, cloud key storage."""
import json

import httpx
import pytest

from app.config import settings
from app.humanizer import providers
from app.humanizer.engine import clean_output


def test_groq_params_keep_reasoning_short():
    assert providers.groq_params("openai/gpt-oss-120b")["include_reasoning"] is False
    assert providers.groq_params("openai/gpt-oss-120b")["reasoning_effort"] == "low"
    assert providers.groq_params("qwen/qwen3.8-27b")["reasoning_effort"] == "none"
    assert "reasoning_effort" not in providers.groq_params("llama-3.3-70b-versatile")


def test_cloud_engine_disabled_without_key(monkeypatch):
    monkeypatch.setattr(settings, "humanizer_cloud_provider", "groq")
    monkeypatch.setattr(settings, "humanizer_cloud_api_key", None)
    assert isinstance(providers.build_provider("cloud"), providers.DisabledProvider)
    monkeypatch.setattr(settings, "humanizer_cloud_api_key", "gsk_test_key_123456")
    p = providers.build_provider("cloud")
    assert p.name == "groq" and not p.local and p.base_url == providers.GROQ_URL
    assert p.extra["include_reasoning"] is False


def test_clean_output_strips_thinking():
    assert clean_output("<think>plan the edit</think>\n\nThe revised text.") == "The revised text."


class _Resp:
    def __init__(self, status, payload, text=""):
        self.status_code, self._p, self.text, self.headers = status, payload, text or json.dumps(payload), {}

    def json(self):
        return self._p


def test_ollama_native_think_off_and_fallback(monkeypatch):
    calls = []

    def fake_post(url, json=None, timeout=None, **kw):
        calls.append((url, dict(json)))
        if "think" in json:
            return _Resp(400, {"error": "registry.ollama.ai/library/x does not support thinking"})
        return _Resp(200, {"message": {"content": "Rewritten."}})

    monkeypatch.setattr(providers.httpx, "post", fake_post)
    p = providers.OllamaProvider("http://localhost:11434/v1", "qwen2.5:3b")
    assert p.base_url == "http://localhost:11434"
    assert p.complete("sys", "user") == "Rewritten."
    assert calls[0][0].endswith("/api/chat") and calls[0][1]["think"] is False
    assert calls[0][1]["options"]["num_ctx"] == settings.humanizer_num_ctx
    assert "think" not in calls[1][1]
    p.complete("sys", "again")
    assert "think" not in calls[2][1]          # remembered: no second failed call


def test_ollama_missing_model_message(monkeypatch):
    monkeypatch.setattr(providers.httpx, "post", lambda *a, **k: _Resp(404, {"error": "model not found"}))
    with pytest.raises(providers.ProviderError, match="ollama pull qwen3.5:4b"):
        providers.OllamaProvider("http://localhost:11434", "qwen3.5:4b").complete("s", "u")


def test_groq_retries_after_rate_limit(monkeypatch):
    seq = [_Resp(429, {}), _Resp(200, {"choices": [{"message": {"content": "ok"}}]})]
    seq[0].headers = {"retry-after": "1"}
    monkeypatch.setattr(providers.httpx, "post", lambda *a, **k: seq.pop(0))
    monkeypatch.setattr(providers.time, "sleep", lambda s: None)
    p = providers.OpenAICompatibleProvider("groq", providers.GROQ_URL, "openai/gpt-oss-120b", "k" * 20,
                                           local=False, retries_429=2)
    assert p.complete("s", "u") == "ok"


def test_names_are_protected():
    from app.humanizer.engine import protected_items, verify
    t = ("The first meeting was at a shop in Clapham, South London, run by Fred Melville. "
         "However, staff at Sultan Qaboos University disagreed.")
    names = [v for k, v in protected_items(t) if k == "name"]
    assert {"Clapham", "South London", "Fred Melville", "Sultan Qaboos University"} <= set(names)
    assert "However" not in names and "The" not in names
    chk = verify(t, t.replace("Fred Melville", "a collector"))
    assert not chk["ok"] and chk["missing"] == ["Fred Melville"]
    assert verify(t, t.replace("However, staff", "Staff"))["ok"]
