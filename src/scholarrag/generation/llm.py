"""LLM clients behind one interface (FR-21): Ollama (local, default) and Anthropic (opt-in)."""

from __future__ import annotations

import os
from collections.abc import Callable
from typing import Any, Protocol

import httpx

from scholarrag.config import LLMConfig
from scholarrag.logs import get_logger

log = get_logger("llm")


class LLMError(RuntimeError):
    pass


class LLM(Protocol):
    name: str
    is_local: bool

    def complete(self, system: str, user: str) -> str: ...


class OllamaClient:
    is_local = True

    def __init__(self, cfg: LLMConfig) -> None:
        self.cfg = cfg
        self.name = f"ollama:{cfg.model}"

    def complete(self, system: str, user: str) -> str:
        options: dict[str, Any] = {"seed": self.cfg.seed, "num_predict": self.cfg.max_tokens}
        if self.cfg.temperature is not None:
            options["temperature"] = self.cfg.temperature
        body = {
            "model": self.cfg.model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "stream": False,
            "options": options,
        }
        try:
            r = httpx.post(
                f"{self.cfg.base_url.rstrip('/')}/api/chat", json=body, timeout=self.cfg.timeout_s
            )
            r.raise_for_status()
        except httpx.ConnectError as exc:
            raise LLMError(
                f"cannot reach Ollama at {self.cfg.base_url}. Install it from ollama.com, "
                f"then run `ollama pull {self.cfg.model}` and `ollama serve`."
            ) from exc
        except httpx.HTTPStatusError as exc:
            raise LLMError(f"Ollama error {exc.response.status_code}: {exc.response.text}") from exc
        return str(r.json()["message"]["content"]).strip()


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

    def complete(self, system: str, user: str) -> str:
        body: dict[str, Any] = {
            "model": self.cfg.model,
            "max_tokens": self.cfg.max_tokens,
            "system": system,
            "messages": [{"role": "user", "content": user}],
        }
        if self.cfg.temperature is not None:
            body["temperature"] = self.cfg.temperature
        try:
            r = httpx.post(
                f"{self.cfg.api_base_url.rstrip('/')}/v1/messages",
                json=body,
                headers=self._headers,
                timeout=self.cfg.timeout_s,
            )
            r.raise_for_status()
        except httpx.HTTPStatusError as exc:
            raise LLMError(
                f"Anthropic error {exc.response.status_code}: {exc.response.text}"
            ) from exc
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


def build_llm(cfg: LLMConfig) -> LLM:
    if cfg.provider == "ollama":
        return OllamaClient(cfg)
    if cfg.provider == "anthropic":
        return AnthropicClient(cfg)
    raise LLMError("provider 'fake' must be injected programmatically (tests only)")
