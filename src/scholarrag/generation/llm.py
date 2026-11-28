"""LLM clients behind one interface (FR-21): Ollama (local, default) and Anthropic (opt-in)."""

from __future__ import annotations

import json
import os
import re
from collections.abc import Callable, Iterator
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
        key = os.environ.get(cfg.api_key_env)
        if not key:
            raise LLMError(f"set {cfg.api_key_env} in the environment to use the Anthropic API")
        self.cfg = cfg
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
        return f"{self.cfg.api_base_url.rstrip('/')}/v1/messages"

    def stream(self, system: str, user: str) -> Iterator[str]:
        # Server-sent events; text arrives in content_block_delta / text_delta events.
        body = {**self._body(system, user), "stream": True}
        try:
            yield from self._stream_events(body)
        except httpx.TransportError as exc:
            raise _transport_error("the Anthropic API", self.cfg.api_base_url, exc) from exc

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
            raise _transport_error("the Anthropic API", self.cfg.api_base_url, exc) from exc
        parts = r.json().get("content", [])
        return "".join(p.get("text", "") for p in parts if p.get("type") == "text").strip()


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
    raise LLMError("provider 'fake' must be injected programmatically (tests only)")
