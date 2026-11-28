"""Hosted OpenAI-compatible providers (Groq, Gemini, OpenRouter, ...), retries, .env."""

from __future__ import annotations

import json
import os
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import httpx
import pytest
import yaml
from typer.testing import CliRunner

from scholarrag.cli import app as cli_app
from scholarrag.config import FaithfulnessConfig, LLMConfig, load_dotenv
from scholarrag.generation import llm as llm_mod
from scholarrag.generation.llm import (
    PRESETS,
    LLMError,
    OpenAICompatClient,
    build_llm,
    filter_think,
    strip_think,
)


@pytest.fixture
def sleeps(monkeypatch: pytest.MonkeyPatch) -> list[float]:
    calls: list[float] = []
    monkeypatch.setattr(llm_mod, "_sleep", calls.append)
    return calls


@pytest.fixture
def groq_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GROQ_API_KEY", "gsk-test")


def _resp(status: int, body: Any = None, headers: dict[str, str] | None = None) -> httpx.Response:
    req = httpx.Request("POST", "https://example.test")
    if isinstance(body, str):
        return httpx.Response(status, text=body, headers=headers, request=req)
    return httpx.Response(status, json=body, headers=headers, request=req)


def _chat(text: str) -> dict[str, Any]:
    return {"choices": [{"message": {"role": "assistant", "content": text}}]}


def _fake_post(monkeypatch: pytest.MonkeyPatch, responses: list[httpx.Response],
               seen: list[dict[str, Any]]) -> None:
    queue = list(responses)

    def post(url: str, **kw: Any) -> httpx.Response:
        seen.append({"url": url, **kw})
        return queue.pop(0)

    monkeypatch.setattr(llm_mod.httpx, "post", post)


# construction --------------------------------------------------------------------
def test_presets_and_keys(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in ("groq", "gemini", "openrouter", "cerebras", "mistral", "openai"):
        monkeypatch.delenv(PRESETS[name].key_env, raising=False)
        with pytest.raises(LLMError, match=PRESETS[name].key_env):
            build_llm(LLMConfig(provider=name, model="m"))  # type: ignore[arg-type]
    monkeypatch.setenv("GEMINI_API_KEY", "k")
    client = build_llm(LLMConfig(provider="gemini", model="gemini-x"))
    assert isinstance(client, OpenAICompatClient) and not client.is_local
    assert client.base == "https://generativelanguage.googleapis.com/v1beta/openai"
    assert client.name == "gemini:gemini-x"
    # A local OpenAI-compatible server (LM Studio, vLLM, llama.cpp) needs no key.
    local = build_llm(LLMConfig(provider="openai", model="m",
                                api_base_url="http://localhost:1234/v1"))
    assert local.is_local
    monkeypatch.setenv("MY_KEY", "k")
    custom = OpenAICompatClient(LLMConfig(provider="openai", model="m", api_key_env="MY_KEY"))
    assert custom._headers["authorization"] == "Bearer k"


# complete ----------------------------------------------------------------------------
def test_complete_body_and_think_stripping(monkeypatch: pytest.MonkeyPatch, groq_key: None
                                           ) -> None:
    seen: list[dict[str, Any]] = []
    _fake_post(monkeypatch, [_resp(200, _chat("<think>hmm</think>Grounded [1]."))], seen)
    client = build_llm(LLMConfig(provider="groq", model="openai/gpt-oss-20b", max_tokens=99))
    assert client.complete("sys", "user") == "Grounded [1]."
    req = seen[0]
    assert req["url"] == "https://api.groq.com/openai/v1/chat/completions"
    assert req["headers"]["authorization"] == "Bearer gsk-test"
    body = req["json"]
    assert body["model"] == "openai/gpt-oss-20b" and body["max_tokens"] == 99
    assert body["messages"][0] == {"role": "system", "content": "sys"}
    assert body["temperature"] == 0.0 and "seed" not in body and body["stream"] is False


def test_retries_rate_limits(monkeypatch: pytest.MonkeyPatch, groq_key: None,
                             sleeps: list[float]) -> None:
    seen: list[dict[str, Any]] = []
    _fake_post(monkeypatch, [_resp(429, "slow down", {"retry-after": "2"}),
                             _resp(503, "busy"), _resp(200, _chat("ok"))], seen)
    client = build_llm(LLMConfig(provider="groq", model="m"))
    assert client.complete("s", "u") == "ok"
    assert sleeps == [2.0, 2.0]  # Retry-After honoured, then exponential backoff (2**1)

    _fake_post(monkeypatch, [_resp(429, "nope")] * 3, seen)
    client = build_llm(LLMConfig(provider="groq", model="m", max_retries=2))
    with pytest.raises(LLMError, match="Rate limit still hit"):
        client.complete("s", "u")


def test_helpful_errors(monkeypatch: pytest.MonkeyPatch, groq_key: None) -> None:
    seen: list[dict[str, Any]] = []
    client = build_llm(LLMConfig(provider="groq", model="llama3.1:8b"))
    _fake_post(monkeypatch, [_resp(404, "The model `llama3.1:8b` does not exist")], seen)
    with pytest.raises(LLMError, match=r"console\.groq\.com/docs/models"):
        client.complete("s", "u")
    _fake_post(monkeypatch, [_resp(401, "invalid api key")], seen)
    with pytest.raises(LLMError, match="GROQ_API_KEY"):
        client.complete("s", "u")

    def boom(*a: Any, **kw: Any) -> Any:
        raise httpx.ReadTimeout("slow")

    monkeypatch.setattr(llm_mod.httpx, "post", boom)
    with pytest.raises(LLMError, match="timed out"):
        client.complete("s", "u")


# stream ------------------------------------------------------------------------------
class _StreamResp:
    def __init__(self, status: int, lines: list[str], headers: dict[str, str] | None = None
                 ) -> None:
        self.status_code, self._lines = status, lines
        self.headers = httpx.Headers(headers or {})
        self.text = "\n".join(lines)

    def read(self) -> bytes:
        return self.text.encode()

    def iter_lines(self) -> Iterator[str]:
        yield from self._lines


def _sse(*deltas: str) -> list[str]:
    lines = [f"data: {json.dumps({'choices': [{'delta': {'content': d}}]})}" for d in deltas]
    return [*lines, "", "data: [DONE]"]


def _fake_stream(monkeypatch: pytest.MonkeyPatch, responses: list[_StreamResp],
                 seen: list[dict[str, Any]]) -> None:
    queue = list(responses)

    @contextmanager
    def stream(method: str, url: str, **kw: Any) -> Iterator[_StreamResp]:
        seen.append({"url": url, **kw})
        yield queue.pop(0)

    monkeypatch.setattr(llm_mod.httpx, "stream", stream)


def test_stream(monkeypatch: pytest.MonkeyPatch, groq_key: None, sleeps: list[float]) -> None:
    seen: list[dict[str, Any]] = []
    _fake_stream(monkeypatch, [
        _StreamResp(429, ["busy"], {"retry-after": "1"}),
        _StreamResp(200, [": keep-alive",
                          *_sse("<thi", "nk>plan</th", "ink>Dense ", "helps [1].")]),
    ], seen)
    client = build_llm(LLMConfig(provider="groq", model="m"))
    assert "".join(client.stream("s", "u")) == "Dense helps [1]."
    assert sleeps == [1.0] and seen[-1]["json"]["stream"] is True

    _fake_stream(monkeypatch, [_StreamResp(200, ['data: {"error": {"message": "quota"}}'])],
                 seen)
    with pytest.raises(LLMError, match="quota"):
        list(client.stream("s", "u"))
    _fake_stream(monkeypatch, [_StreamResp(400, ["model not found"])], seen)
    with pytest.raises(LLMError, match="docs/models"):
        list(client.stream("s", "u"))


def test_think_filters() -> None:
    assert strip_think("<think>a\nb</think>Answer") == "Answer"
    assert strip_think("Answer <think>unfinished") == "Answer "
    assert "".join(filter_think(iter(["A <", "think>x</think", "> B <t", "ag> C"]))) == \
        "A  B <tag> C"
    assert "".join(filter_think(iter(["no tags at all"]))) == "no tags at all"
    assert "".join(filter_think(iter(["<think>never closed"]))) == ""


# judge on another provider -------------------------------------------------------------
def test_judge_can_use_another_provider() -> None:
    base = LLMConfig(provider="groq", model="gen-model")
    judge = FaithfulnessConfig(provider="gemini", model="judge-model").judge_llm_config(base)
    assert (judge.provider, judge.model) == ("gemini", "judge-model")


# .env and default config -----------------------------------------------------------------
def test_load_dotenv(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    env = tmp_path / ".env"
    env.write_text('# comment\nexport A_KEY="quoted value"\nB_KEY=plain # note\n'
                   "C_KEY='single'\nEXISTING=from-file\nnot a line\n\n")
    monkeypatch.setenv("EXISTING", "from-shell")
    for k in ("A_KEY", "B_KEY", "C_KEY"):
        monkeypatch.delenv(k, raising=False)
    assert load_dotenv(env) == []  # tests opt out via SCHOLARRAG_NO_DOTENV
    monkeypatch.delenv("SCHOLARRAG_NO_DOTENV")
    assert load_dotenv(env) == ["A_KEY", "B_KEY", "C_KEY"]
    assert os.environ["A_KEY"] == "quoted value" and os.environ["B_KEY"] == "plain"
    assert os.environ["C_KEY"] == "single" and os.environ["EXISTING"] == "from-shell"
    for k in ("A_KEY", "B_KEY", "C_KEY"):
        monkeypatch.delenv(k)
    assert load_dotenv(tmp_path / "missing") == []


def test_default_yaml_sections_are_top_level() -> None:
    # Regression: `api:` once ended up nested under `llm:` (and was silently ignored).
    root = Path(__file__).resolve().parents[1]
    data = yaml.safe_load((root / "configs/default.yaml").read_text())
    assert "api" in data and "api" not in data["llm"] and "cors_origins" not in data["llm"]
    assert data["llm"]["seed"] == 42 and data["seed"] == 42
    assert set(data["llm"]) <= set(LLMConfig.model_fields)
    assert set(data["faithfulness"]) <= set(FaithfulnessConfig.model_fields)


# CLI -------------------------------------------------------------------------------------
def test_check_llm_cli(monkeypatch: pytest.MonkeyPatch, groq_key: None, tmp_path: Path) -> None:
    seen: list[dict[str, Any]] = []
    _fake_post(monkeypatch, [_resp(200, _chat("OK")), _resp(200, _chat("OK"))], seen)
    cfg = tmp_path / "c.yaml"
    cfg.write_text("llm:\n  provider: groq\n  model: gen\nfaithfulness:\n  model: judge\n")
    runner = CliRunner()
    r = runner.invoke(cli_app, ["--config", str(cfg), "check-llm"])
    assert r.exit_code == 0, r.output
    assert "groq:gen answered 'OK'" in r.output and "hosted" in r.output
    r = runner.invoke(cli_app, ["--config", str(cfg), "check-llm", "--judge"])
    assert r.exit_code == 0 and "groq:judge" in r.output
    monkeypatch.delenv("GROQ_API_KEY")
    r = runner.invoke(cli_app, ["--config", str(cfg), "check-llm"])
    assert r.exit_code == 1 and "GROQ_API_KEY" in r.output
