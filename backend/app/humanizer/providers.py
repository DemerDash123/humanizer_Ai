"""LLM provider abstraction for the Humanizer.

Providers
  * ollama / openai_compatible - any server implementing POST {base}/chat/completions
                                  (Ollama, LM Studio, vLLM, llama.cpp server, OpenAI, Groq, ...)
  * openai                     - OpenAI's API (openai_compatible with the default base URL)
  * anthropic                  - official Anthropic Python SDK
Credentials come from environment/.env, or (desktop single-user mode only) from the in-app Settings page,
where the key is stored encrypted at rest. They are never logged or returned by the API.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass

import httpx

from ..config import settings

log = logging.getLogger("textlens.humanizer")


class ProviderError(Exception):
    """Safe-to-display provider failure."""


@dataclass
class ProviderInfo:
    name: str
    model: str
    base_url: str | None
    local: bool
    configured: bool


class Provider:
    name = "base"
    local = False

    def complete(self, system: str, user: str) -> str:  # pragma: no cover - interface
        raise NotImplementedError

    def info(self) -> ProviderInfo:
        return ProviderInfo(self.name, getattr(self, "model", ""), getattr(self, "base_url", None), self.local, True)

    def health(self) -> tuple[bool, str]:
        return True, "ok"


class OpenAICompatibleProvider(Provider):
    def __init__(self, name: str, base_url: str, model: str, api_key: str | None, local: bool):
        self.name, self.base_url, self.model, self._key, self.local = name, base_url.rstrip("/"), model, api_key, local

    def _headers(self):
        h = {"Content-Type": "application/json"}
        if self._key:
            h["Authorization"] = f"Bearer {self._key}"
        return h

    def complete(self, system: str, user: str) -> str:
        body = {
            "model": self.model,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
            "temperature": settings.humanizer_temperature,
            "stream": False,
        }
        try:
            r = httpx.post(f"{self.base_url}/chat/completions", json=body, headers=self._headers(),
                           timeout=settings.humanizer_timeout_s)
        except httpx.ConnectError:
            raise ProviderError(f"Could not connect to the {self.name} server at {self.base_url}. Is it running?")
        except httpx.TimeoutException:
            raise ProviderError("The language model took too long to respond. Try a shorter passage or a faster model.")
        if r.status_code == 401 or r.status_code == 403:
            raise ProviderError(f"The {self.name} provider rejected the credentials (HTTP {r.status_code}). Check the API key in .env.")
        if r.status_code == 404:
            raise ProviderError(f"Model '{self.model}' was not found on the {self.name} server.")
        if r.status_code == 429:
            raise ProviderError("The language model provider is rate-limiting requests. Wait a moment and try again.")
        if r.status_code >= 400:
            raise ProviderError(f"The {self.name} provider returned an error (HTTP {r.status_code}).")
        try:
            data = r.json()
            content = data["choices"][0]["message"]["content"]
        except (ValueError, KeyError, IndexError, TypeError):
            raise ProviderError("The language model returned an unexpected response format.")
        if not isinstance(content, str) or not content.strip():
            raise ProviderError("The language model returned an empty response.")
        return content

    def health(self):
        try:
            r = httpx.get(f"{self.base_url}/models", headers=self._headers(), timeout=5)
            if r.status_code < 400:
                return True, "reachable"
            return False, f"HTTP {r.status_code}"
        except httpx.HTTPError:
            return False, "unreachable"


class AnthropicProvider(Provider):
    name = "anthropic"
    local = False

    def __init__(self, model: str, api_key: str | None):
        import anthropic
        self.model = model
        self.base_url = None
        # Zero-arg client resolves ANTHROPIC_API_KEY / ant auth profile; explicit key only if configured.
        self._client = anthropic.Anthropic(api_key=api_key, timeout=settings.humanizer_timeout_s) if api_key \
            else anthropic.Anthropic(timeout=settings.humanizer_timeout_s)

    def complete(self, system: str, user: str) -> str:
        import anthropic
        kwargs = dict(model=self.model, max_tokens=16000, system=system,
                      messages=[{"role": "user", "content": user}])
        try:
            if self.model in ("claude-opus-5-5", "claude-sonnet-5-5", "claude-fable-5-2", "claude-fable-5-1", "claude-opus-5"):
                resp = self._client.beta.messages.create(
                    **kwargs, output_config={"effort": "medium"},
                    betas=["server-side-fallback-2026-07-01"], fallbacks="default")
            else:
                resp = self._client.messages.create(**kwargs)
        except anthropic.AuthenticationError:
            raise ProviderError("Anthropic rejected the API key. Check ANTHROPIC_API_KEY / TEXTLENS_HUMANIZER_API_KEY.")
        except anthropic.NotFoundError:
            raise ProviderError(f"Anthropic model '{self.model}' was not found.")
        except anthropic.RateLimitError:
            raise ProviderError("Anthropic is rate-limiting requests. Wait a moment and try again.")
        except anthropic.APIStatusError as e:
            raise ProviderError(f"Anthropic returned an error (HTTP {e.status_code}).")
        except anthropic.APIConnectionError:
            raise ProviderError("Could not connect to the Anthropic API.")
        if resp.stop_reason == "max_tokens":
            raise ProviderError("The rewrite was cut off. Try a shorter passage.")
        if resp.stop_reason == "refusal":
            raise ProviderError("The model declined to rewrite this passage.")
        text = "".join(b.text for b in resp.content if getattr(b, "type", "") == "text")
        if not text.strip():
            raise ProviderError("The language model returned an empty response.")
        return text


    def health(self):
        import anthropic
        try:
            self._client.models.retrieve(self.model)       # free call: checks key, network and model id
            return True, "reachable"
        except anthropic.AuthenticationError:
            return False, "API key rejected"
        except anthropic.NotFoundError:
            return False, "model not found"
        except anthropic.APIConnectionError:
            return False, "no internet connection"
        except anthropic.APIStatusError as e:
            return False, f"HTTP {e.status_code}"


class DisabledProvider(Provider):
    name = "disabled"

    def complete(self, system, user):
        raise ProviderError("The Humanizer has no language model configured. Set TEXTLENS_HUMANIZER_PROVIDER in .env (see README).")

    def info(self):
        return ProviderInfo("disabled", "", None, True, False)

    def health(self):
        return False, "not configured"


_provider: Provider | None = None

# ---------------------------------------------------------------- in-app choice (desktop mode)
CLAUDE_MODELS = {"claude-opus-5-5": "Claude Opus 5.5 (best quality)",
                 "claude-sonnet-5-5": "Claude Sonnet 5.5 (balanced)",
                 "claude-haiku-5-5": "Claude Haiku 5.5 (cheapest, fastest)"}
_CFG = ("system", "settings", "humanizer.json")


def load_choice() -> dict:
    from .. import storage
    try:
        return storage.get_json(*_CFG) or {}
    except Exception:
        return {}


def save_choice(cfg: dict):
    from .. import storage
    storage.put_json(*_CFG, cfg)
    set_provider(None)


def build_provider() -> Provider:
    if settings.single_user:
        c = load_choice()
        if c.get("mode") == "claude":
            key = c.get("api_key") or settings.humanizer_api_key
            if not key:
                return DisabledProvider()
            return AnthropicProvider(c.get("claude_model") or "claude-opus-5-5", key)
    p = settings.humanizer_provider.lower()
    if p == "ollama":
        return OpenAICompatibleProvider("ollama", settings.humanizer_base_url or "http://localhost:11434/v1",
                                        settings.humanizer_model, settings.humanizer_api_key, local=True)
    if p == "openai_compatible":
        if not settings.humanizer_base_url:
            return DisabledProvider()
        local = any(h in settings.humanizer_base_url for h in ("localhost", "127.0.0.1", "0.0.0.0"))
        return OpenAICompatibleProvider("openai_compatible", settings.humanizer_base_url, settings.humanizer_model,
                                        settings.humanizer_api_key, local=local)
    if p == "openai":
        return OpenAICompatibleProvider("openai", settings.humanizer_base_url or "https://api.openai.com/v1",
                                        settings.humanizer_model, settings.humanizer_api_key, local=False)
    if p == "anthropic":
        return AnthropicProvider(settings.humanizer_model, settings.humanizer_api_key)
    return DisabledProvider()


def get_provider() -> Provider:
    global _provider
    if _provider is None:
        _provider = build_provider()
    return _provider


def set_provider(p: Provider | None):
    """Used by tests to inject a fake provider."""
    global _provider
    _provider = p
