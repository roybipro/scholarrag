"""LLM clients behind one interface (FR-21): Ollama (local, default), Anthropic, and any
OpenAI-compatible API (Groq, Gemini, OpenRouter, Cerebras, Mistral, ...). Hosted clients
send the question and retrieved passages to the provider (NFR-5) and log that they do."""

from __future__ import annotations

import json
import os
import re
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from typing import Any, Protocol

import httpx

from scholarrag.config import LLMConfig
from scholarrag.logs import get_logger

log = get_logger("llm")


class LLMError(RuntimeError):
    pass


def _transport_error(who: str, url: str, exc: httpx.TransportError) -> LLMError:
    if isinstance(exc, httpx.TimeoutException):
        return LLMError(f"{who} at {url} timed out ({type(exc).__name__}); raise llm.timeout_s "
                        "or check that the server is running")
    return LLMError(f"network error talking to {who} at {url}: {exc}")


class LLM(Protocol):
    name: str
    is_local: bool

    def complete(self, system: str, user: str) -> str: ...

    def stream(self, system: str, user: str) -> Iterator[str]:
        """Yield the answer as text deltas (FR-22). Concatenated, equals `complete`."""
        ...


class OllamaClient:
    is_local = True

    def __init__(self, cfg: LLMConfig) -> None:
        self.cfg = cfg
        self.name = f"ollama:{cfg.model}"

    def _body(self, system: str, user: str, stream: bool) -> dict[str, Any]:
        options: dict[str, Any] = {"seed": self.cfg.seed, "num_predict": self.cfg.max_tokens}
        if self.cfg.temperature is not None:
            options["temperature"] = self.cfg.temperature
        return {
            "model": self.cfg.model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "stream": stream,
            "options": options,
        }

    @property
    def _url(self) -> str:
        return f"{self.cfg.base_url.rstrip('/')}/api/chat"

    def _connect_error(self, exc: Exception) -> LLMError:
        return LLMError(
            f"cannot reach Ollama at {self.cfg.base_url}. Install it from ollama.com, "
            f"then run `ollama pull {self.cfg.model}` and `ollama serve`."
        )

    def complete(self, system: str, user: str) -> str:
        try:
            r = httpx.post(self._url, json=self._body(system, user, False),
                           timeout=self.cfg.timeout_s)
            r.raise_for_status()
        except httpx.ConnectError as exc:
            raise self._connect_error(exc) from exc
        except httpx.HTTPStatusError as exc:
            raise LLMError(f"Ollama error {exc.response.status_code}: {exc.response.text}") from exc
        except httpx.TransportError as exc:
            raise _transport_error("Ollama", self.cfg.base_url, exc) from exc
        return str(r.json()["message"]["content"]).strip()

    def stream(self, system: str, user: str) -> Iterator[str]:
        # Ollama streams newline-delimited JSON objects, one per token batch.
        try:
            with httpx.stream("POST", self._url, json=self._body(system, user, True),
                              timeout=self.cfg.timeout_s) as r:
                if r.status_code >= 400:
                    r.read()
                    raise LLMError(f"Ollama error {r.status_code}: {r.text}")
                for line in r.iter_lines():
                    if not line.strip():
                        continue
                    obj = json.loads(line)
                    if obj.get("error"):
                        raise LLMError(f"Ollama error: {obj['error']}")
                    text = obj.get("message", {}).get("content", "")
                    if text:
                        yield text
                    if obj.get("done"):
                        return
        except httpx.ConnectError as exc:
            raise self._connect_error(exc) from exc
        except httpx.TransportError as exc:
            raise _transport_error("Ollama", self.cfg.base_url, exc) from exc


class AnthropicClient:
    """Opt-in hosted API. Retrieved paper text is sent to the provider (NFR-5)."""

    is_local = False

    def __init__(self, cfg: LLMConfig) -> None:
        key_env = cfg.api_key_env or "ANTHROPIC_API_KEY"
        key = os.environ.get(key_env)
        if not key:
            raise LLMError(f"set {key_env} in the environment to use the Anthropic API")
        self.cfg = cfg
        self._base = (cfg.api_base_url or "https://api.anthropic.com").rstrip("/")
        self.name = f"anthropic:{cfg.model}"
        self._headers = {
            "x-api-key": key,
            "anthropic-version": "2023-06-01",
            "content-type": "application/json",
        }
        log.warning(
            "external_llm_enabled",
            extra={"provider": "anthropic", "model": cfg.model,
                   "data_sent": "question + retrieved passages"},
        )

    def _body(self, system: str, user: str) -> dict[str, Any]:
        body: dict[str, Any] = {
            "model": self.cfg.model,
            "max_tokens": self.cfg.max_tokens,
            "system": system,
            "messages": [{"role": "user", "content": user}],
        }
        if self.cfg.temperature is not None:
            body["temperature"] = self.cfg.temperature
        return body

    @property
    def _url(self) -> str:
        return f"{self._base}/v1/messages"

    def stream(self, system: str, user: str) -> Iterator[str]:
        # Server-sent events; text arrives in content_block_delta / text_delta events.
        body = {**self._body(system, user), "stream": True}
        try:
            yield from self._stream_events(body)
        except httpx.TransportError as exc:
            raise _transport_error("the Anthropic API", self._base, exc) from exc

    def _stream_events(self, body: dict[str, Any]) -> Iterator[str]:
        with httpx.stream("POST", self._url, json=body, headers=self._headers,
                          timeout=self.cfg.timeout_s) as r:
            if r.status_code >= 400:
                r.read()
                raise LLMError(f"Anthropic error {r.status_code}: {r.text}")
            for line in r.iter_lines():
                if not line.startswith("data:"):
                    continue
                event = json.loads(line[5:].strip() or "{}")
                kind = event.get("type")
                if kind == "content_block_delta":
                    delta = event.get("delta", {})
                    if delta.get("type") == "text_delta" and delta.get("text"):
                        yield delta["text"]
                elif kind == "error":
                    raise LLMError(f"Anthropic error: {event.get('error', {}).get('message')}")
                elif kind == "message_stop":
                    return

    def complete(self, system: str, user: str) -> str:
        try:
            r = httpx.post(
                self._url,
                json=self._body(system, user),
                headers=self._headers,
                timeout=self.cfg.timeout_s,
            )
            r.raise_for_status()
        except httpx.HTTPStatusError as exc:
            raise LLMError(
                f"Anthropic error {exc.response.status_code}: {exc.response.text}"
            ) from exc
        except httpx.TransportError as exc:
            raise _transport_error("the Anthropic API", self._base, exc) from exc
        parts = r.json().get("content", [])
        return "".join(p.get("text", "") for p in parts if p.get("type") == "text").strip()


@dataclass(frozen=True)
class Preset:
    base_url: str
    key_env: str
    models_url: str  # where to look up current model IDs (free tiers change often)
    label: str


PRESETS: dict[str, Preset] = {
    "openai": Preset("https://api.openai.com/v1", "OPENAI_API_KEY",
                     "https://platform.openai.com/docs/models", "OpenAI"),
    "groq": Preset("https://api.groq.com/openai/v1", "GROQ_API_KEY",
                   "https://console.groq.com/docs/models", "Groq"),
    "gemini": Preset("https://generativelanguage.googleapis.com/v1beta/openai",
                     "GEMINI_API_KEY", "https://ai.google.dev/gemini-api/docs/models",
                     "Google Gemini"),
    "openrouter": Preset("https://openrouter.ai/api/v1", "OPENROUTER_API_KEY",
                         "https://openrouter.ai/models?max_price=0", "OpenRouter"),
    "cerebras": Preset("https://api.cerebras.ai/v1", "CEREBRAS_API_KEY",
                       "https://inference-docs.cerebras.ai/models/overview", "Cerebras"),
    "mistral": Preset("https://api.mistral.ai/v1", "MISTRAL_API_KEY",
                      "https://docs.mistral.ai/getting-started/models/", "Mistral"),
}
RETRY_STATUS = {429, 500, 502, 503, 504}
_sleep = time.sleep  # swapped out in tests


def _retry_delay(attempt: int, retry_after: str | None) -> float:
    if retry_after:
        try:
            return min(60.0, max(0.0, float(retry_after)))
        except ValueError:
            pass
    return min(60.0, 2.0 ** attempt)


_THINK = re.compile(r"<think>.*?(</think>|$)", re.S)


def strip_think(text: str) -> str:
    """Drop <think>...</think> blocks that some reasoning models put in their answer."""
    return _THINK.sub("", text)


def filter_think(deltas: Iterator[str]) -> Iterator[str]:
    """Streaming version of strip_think: tags may arrive split across deltas."""
    buf, inside = "", False
    for d in deltas:
        buf += d
        out = []
        while buf:
            tag = "</think>" if inside else "<think>"
            i = buf.find(tag)
            if i == -1:
                # Keep a possible partial tag at the end for the next delta.
                keep = next((k for k in range(min(len(tag) - 1, len(buf)), 0, -1)
                             if tag.startswith(buf[-k:])), 0)
                if not inside:
                    out.append(buf[:len(buf) - keep])
                buf = buf[len(buf) - keep:]
                break
            if not inside:
                out.append(buf[:i])
            buf, inside = buf[i + len(tag):], not inside
        text = "".join(out)
        if text:
            yield text
    if buf and not inside:
        yield buf


class OpenAICompatClient:
    """OpenAI-style /chat/completions. Presets cover hosted APIs with free tiers; `openai`
    with `api_base_url` covers anything else that speaks the protocol."""

    is_local = False

    def __init__(self, cfg: LLMConfig) -> None:
        preset = PRESETS[cfg.provider]
        self.cfg = cfg
        self.preset = preset
        self.base = (cfg.api_base_url or preset.base_url).rstrip("/")
        self.is_local = self.base.startswith(("http://localhost", "http://127.0.0.1"))
        key_env = cfg.api_key_env or preset.key_env
        key = os.environ.get(key_env)
        if not key and not self.is_local:
            raise LLMError(
                f"set {key_env} in the environment (or in .env) to use {preset.label}; "
                f"get a key from the provider's console"
            )
        self.name = f"{cfg.provider}:{cfg.model}"
        self._headers = {"content-type": "application/json"}
        if key:
            self._headers["authorization"] = f"Bearer {key}"
        if not self.is_local:
            log.warning(
                "external_llm_enabled",
                extra={"provider": cfg.provider, "model": cfg.model, "endpoint": self.base,
                       "data_sent": "question + retrieved passages",
                       "note": "free tiers may use prompts to improve the provider's models"},
            )

    def _body(self, system: str, user: str, stream: bool) -> dict[str, Any]:
        body: dict[str, Any] = {
            "model": self.cfg.model,
            "messages": [{"role": "system", "content": system},
                         {"role": "user", "content": user}],
            "max_tokens": self.cfg.max_tokens,
            "stream": stream,
        }
        if self.cfg.temperature is not None:
            body["temperature"] = self.cfg.temperature
        if self.cfg.provider == "openai":
            body["seed"] = self.cfg.seed  # not every compatible API accepts it
        return body

    def _error(self, status: int, text: str) -> LLMError:
        hint = ""
        if status in (400, 404) and "model" in text.lower():
            hint = (f" Check llm.model ({self.cfg.model!r}) against the current list: "
                    f"{self.preset.models_url}")
        elif status in (401, 403):
            hint = f" Check the API key in {self.cfg.api_key_env or self.preset.key_env}."
        elif status == 429:
            hint = (" Rate limit still hit after retries; free tiers have per-minute and "
                    "per-day caps. Wait, lower the load, or use another provider for the judge.")
        return LLMError(f"{self.preset.label} error {status}: {text[:500]}.{hint}")

    def complete(self, system: str, user: str) -> str:
        url = f"{self.base}/chat/completions"
        for attempt in range(self.cfg.max_retries + 1):
            try:
                r = httpx.post(url, json=self._body(system, user, False),
                               headers=self._headers, timeout=self.cfg.timeout_s)
            except httpx.TransportError as exc:
                raise _transport_error(self.preset.label, self.base, exc) from exc
            if r.status_code in RETRY_STATUS and attempt < self.cfg.max_retries:
                delay = _retry_delay(attempt, r.headers.get("retry-after"))
                log.warning("llm_retry", extra={"status": r.status_code, "delay_s": delay})
                _sleep(delay)
                continue
            if r.status_code >= 400:
                raise self._error(r.status_code, r.text)
            choices = r.json().get("choices") or [{}]
            content = (choices[0].get("message") or {}).get("content") or ""
            return strip_think(str(content)).strip()
        raise AssertionError("unreachable")

    def stream(self, system: str, user: str) -> Iterator[str]:
        yield from filter_think(self._raw_stream(system, user))

    def _raw_stream(self, system: str, user: str) -> Iterator[str]:
        url = f"{self.base}/chat/completions"
        try:
            for attempt in range(self.cfg.max_retries + 1):
                with httpx.stream("POST", url, json=self._body(system, user, True),
                                  headers=self._headers, timeout=self.cfg.timeout_s) as r:
                    if r.status_code in RETRY_STATUS and attempt < self.cfg.max_retries:
                        r.read()
                        delay = _retry_delay(attempt, r.headers.get("retry-after"))
                        log.warning("llm_retry", extra={"status": r.status_code,
                                                        "delay_s": delay})
                        _sleep(delay)
                        continue
                    if r.status_code >= 400:
                        r.read()
                        raise self._error(r.status_code, r.text)
                    for line in r.iter_lines():
                        if not line.startswith("data:"):
                            continue
                        data = line[5:].strip()
                        if data == "[DONE]":
                            return
                        event = json.loads(data)
                        if event.get("error"):
                            raise LLMError(f"{self.preset.label} error: {event['error']}")
                        for choice in event.get("choices") or []:
                            text = (choice.get("delta") or {}).get("content")
                            if text:
                                yield text
                    return
        except httpx.TransportError as exc:
            raise _transport_error(self.preset.label, self.base, exc) from exc


class FakeLLM:
    """Scripted LLM for tests: `responder(system, user) -> str`."""

    is_local = True

    def __init__(self, responder: Callable[[str, str], str]) -> None:
        self.name = "fake"
        self.responder = responder
        self.calls: list[tuple[str, str]] = []

    def complete(self, system: str, user: str) -> str:
        self.calls.append((system, user))
        return self.responder(system, user)

    def stream(self, system: str, user: str) -> Iterator[str]:
        yield from re.findall(r"\S+\s*", self.complete(system, user))


def build_llm(cfg: LLMConfig) -> LLM:
    if cfg.provider == "ollama":
        return OllamaClient(cfg)
    if cfg.provider == "anthropic":
        return AnthropicClient(cfg)
    if cfg.provider in PRESETS:
        return OpenAICompatClient(cfg)
    raise LLMError("provider 'fake' must be injected programmatically (tests only)")
