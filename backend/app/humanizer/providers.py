"""LLM provider abstraction for the Humanizer.

Two engines can be configured side by side:
  * local  (TEXTLENS_HUMANIZER_*)        default; usually Ollama on this computer
  * cloud  (TEXTLENS_HUMANIZER_CLOUD_*)  optional, e.g. Groq's free tier with a much larger model
Providers
  * ollama            - Ollama's native /api/chat (thinking off, bounded context for small PCs)
  * openai_compatible - any server implementing POST {base}/chat/completions (LM Studio, vLLM, ...)
  * groq              - Groq's OpenAI-compatible API, with reasoning kept short and hidden
  * openai            - OpenAI's API
  * anthropic         - official Anthropic Python SDK
Credentials come only from environment/.env/settings file; they are never logged or returned by the API.
"""
from __future__ import annotations

import logging
import re
import time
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
    def __init__(self, name: str, base_url: str, model: str, api_key: str | None, local: bool,
                 extra: dict | None = None, retries_429: int = 0):
        self.name, self.base_url, self.model, self._key, self.local = name, base_url.rstrip("/"), model, api_key, local
        self.extra = extra or {}
        self.retries_429 = retries_429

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
            **self.extra,
        }
        for attempt in range(self.retries_429 + 1):
            try:
                r = httpx.post(f"{self.base_url}/chat/completions", json=body, headers=self._headers(),
                               timeout=settings.humanizer_timeout_s)
            except httpx.ConnectError:
                raise ProviderError(f"Could not connect to the {self.name} server at {self.base_url}. Is it running?")
            except httpx.TimeoutException:
                raise ProviderError("The language model took too long to respond. Try a shorter passage or a faster model.")
            if r.status_code != 429 or attempt == self.retries_429:
                break
            # free tiers allow a few thousand tokens per minute: wait as asked, then retry
            try:
                wait = float(r.headers.get("retry-after", "10"))
            except ValueError:
                wait = 10.0
            time.sleep(min(max(wait, 1.0), 30.0))
        if r.status_code == 401 or r.status_code == 403:
            raise ProviderError(f"The {self.name} provider rejected the credentials (HTTP {r.status_code}). Check the API key in .env.")
        if r.status_code == 404:
            raise ProviderError(f"Model '{self.model}' was not found on the {self.name} server.")
        if r.status_code == 429:
            raise ProviderError("The language model provider is rate-limiting requests (free-tier limit). Wait a minute and try again.")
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


class OllamaProvider(Provider):
    """Ollama's native API, so thinking can be switched off (Qwen 3.x, etc.) and the context kept small."""
    name = "ollama"
    local = True

    def __init__(self, base_url: str, model: str):
        self.base_url = re.sub(r"/v1/?$", "", base_url.rstrip("/"))
        self.model = model
        self._think_ok = True

    def complete(self, system: str, user: str) -> str:
        body = {
            "model": self.model,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
            "stream": False,
            "options": {"temperature": settings.humanizer_temperature, "num_ctx": settings.humanizer_num_ctx},
            "keep_alive": "10m",
        }
        if self._think_ok:
            body["think"] = False
        try:
            r = httpx.post(f"{self.base_url}/api/chat", json=body, timeout=settings.humanizer_timeout_s)
            if r.status_code == 400 and "think" in r.text.lower() and self._think_ok:
                self._think_ok = False          # older Ollama or a model without a thinking switch
                body.pop("think", None)
                r = httpx.post(f"{self.base_url}/api/chat", json=body, timeout=settings.humanizer_timeout_s)
        except httpx.ConnectError:
            raise ProviderError(f"Could not connect to Ollama at {self.base_url}. Is Ollama running?")
        except httpx.TimeoutException:
            raise ProviderError("The local model took too long to respond. Try a shorter passage, a smaller model, "
                                "or the cloud engine.")
        if r.status_code == 404:
            raise ProviderError(f"Model '{self.model}' is not installed in Ollama. Run: ollama pull {self.model}")
        if r.status_code >= 400:
            msg = ""
            try:
                msg = str(r.json().get("error", ""))[:200]
            except ValueError:
                pass
            if "memory" in msg.lower():
                raise ProviderError("Not enough free memory for the local model. Close other programs or pick a smaller "
                                    "model in settings.env, or use the cloud engine.")
            raise ProviderError(f"Ollama returned an error (HTTP {r.status_code}){': ' + msg if msg else ''}.")
        try:
            content = r.json()["message"]["content"]
        except (ValueError, KeyError, TypeError):
            raise ProviderError("The language model returned an unexpected response format.")
        if not isinstance(content, str) or not content.strip():
            raise ProviderError("The language model returned an empty response.")
        return content

    def health(self):
        try:
            r = httpx.get(f"{self.base_url}/api/tags", timeout=5)
            if r.status_code >= 400:
                return False, f"HTTP {r.status_code}"
            names = [m.get("name", "") for m in r.json().get("models", [])]
            if self.model not in names and f"{self.model}:latest" not in names:
                return False, f"model not installed (ollama pull {self.model})"
            return True, "reachable"
        except (httpx.HTTPError, ValueError):
            return False, "unreachable (is Ollama running?)"


GROQ_URL = "https://api.groq.com/openai/v1"


def groq_params(model: str) -> dict:
    """Keep reasoning short and out of the answer, and leave room for the rewrite."""
    m = model.lower()
    extra = {"max_completion_tokens": 4096}
    if "gpt-oss" in m:
        extra.update(reasoning_effort="low", include_reasoning=False)
    elif "qwen" in m:
        extra.update(reasoning_effort="none")
    elif "muse-spark" in m:
        extra.update(reasoning_effort="low", reasoning_format="hidden")
    return extra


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
        if resp.stop_reason == "refusal":
            raise ProviderError("The model declined to rewrite this passage.")
        text = "".join(b.text for b in resp.content if getattr(b, "type", "") == "text")
        if not text.strip():
            raise ProviderError("The language model returned an empty response.")
        return text


class DisabledProvider(Provider):
    name = "disabled"

    def complete(self, system, user):
        raise ProviderError("The Humanizer has no language model configured. Set TEXTLENS_HUMANIZER_PROVIDER in .env (see README).")

    def info(self):
        return ProviderInfo("disabled", "", None, True, False)

    def health(self):
        return False, "not configured"


_providers: dict[str, Provider] = {}
ENGINES = ("local", "cloud")


def _make(provider: str, model: str, base_url: str | None, api_key: str | None) -> Provider:
    p = (provider or "disabled").lower()
    if p == "ollama":
        return OllamaProvider(base_url or "http://localhost:11434", model)
    if p == "groq":
        if not api_key:
            return DisabledProvider()
        return OpenAICompatibleProvider("groq", base_url or GROQ_URL, model, api_key, local=False,
                                        extra=groq_params(model), retries_429=3)
    if p == "openai_compatible":
        if not base_url:
            return DisabledProvider()
        local = any(h in base_url for h in ("localhost", "127.0.0.1", "0.0.0.0"))
        return OpenAICompatibleProvider("openai_compatible", base_url, model, api_key, local=local)
    if p == "openai":
        if not api_key:
            return DisabledProvider()
        return OpenAICompatibleProvider("openai", base_url or "https://api.openai.com/v1", model, api_key, local=False)
    if p == "anthropic":
        return AnthropicProvider(model, api_key)
    return DisabledProvider()


def build_provider(engine: str = "local") -> Provider:
    if engine == "cloud":
        return _make(settings.humanizer_cloud_provider, settings.humanizer_cloud_model,
                     settings.humanizer_cloud_base_url, settings.humanizer_cloud_api_key)
    return _make(settings.humanizer_provider, settings.humanizer_model,
                 settings.humanizer_base_url, settings.humanizer_api_key)


def get_provider(engine: str = "local") -> Provider:
    if engine not in ENGINES:
        engine = "local"
    if engine not in _providers:
        _providers[engine] = build_provider(engine)
    return _providers[engine]


def set_provider(p: Provider | None, engine: str = "local"):
    """Used by tests to inject a fake provider (None = rebuild from settings on next use)."""
    if p is None:
        _providers.pop(engine, None)
    else:
        _providers[engine] = p


def reset_providers():
    _providers.clear()
