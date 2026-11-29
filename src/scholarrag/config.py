"""Typed configuration: YAML file < SCHOLARRAG_* env vars < explicit overrides (CLI flags)."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, Field
from pydantic_settings import (
    BaseSettings,
    PydanticBaseSettingsSource,
    SettingsConfigDict,
    YamlConfigSettingsSource,
)

DEFAULT_CONFIG_PATH = Path("configs/default.yaml")


class PathsConfig(BaseModel):
    data_dir: Path = Path("data")
    raw_dir: Path = Path("data/raw")
    db_path: Path = Path("data/scholarrag.db")
    index_dir: Path = Path("data/indexes")
    runs_dir: Path = Path("runs")


class ChunkingConfig(BaseModel):
    # fixed: windows over each page. section: windows over each section of each page, so
    # no chunk spans a heading (FR-9). Both label chunks with their section (FR-4).
    strategy: Literal["fixed", "section"] = "fixed"
    size: int = Field(default=800, gt=50)
    overlap: int = Field(default=150, ge=0)
    detect_sections: bool = True
    # Section pieces shorter than this (e.g. a heading at the foot of a page) are merged
    # with a neighbour instead of becoming a chunk of their own.
    min_section_chars: int = Field(default=200, ge=0)
    # Canonical names or heading titles to drop entirely, e.g. ["references"].
    exclude_sections: list[str] = Field(default_factory=list)


class EmbeddingConfig(BaseModel):
    provider: Literal["sentence-transformers", "hash"] = "sentence-transformers"
    model: str = "BAAI/bge-small-en-v1.5"
    batch_size: int = 32
    query_prefix: str = ""
    device: str | None = None


class IndexConfig(BaseModel):
    name: str = "default"


class RetrievalConfig(BaseModel):
    mode: Literal["dense", "hybrid"] = "dense"
    top_k: int = Field(default=5, gt=0)
    candidates: int = Field(default=30, gt=0)
    rrf_k: int = 60
    min_score: float | None = None


class RerankConfig(BaseModel):
    enabled: bool = False
    model: str = "BAAI/bge-reranker-base"


# ollama: local (default). anthropic: Claude API. openai: any OpenAI-compatible endpoint
# (set api_base_url). groq / gemini / openrouter / cerebras / mistral: presets for hosted
# OpenAI-compatible APIs with free tiers. fake: tests only.
LLMProvider = Literal["ollama", "anthropic", "openai", "groq", "gemini", "openrouter",
                      "cerebras", "mistral", "fake"]


class LLMConfig(BaseModel):
    provider: LLMProvider = "ollama"
    model: str = "llama3.1:8b"
    base_url: str = "http://localhost:11434"  # Ollama
    # Hosted APIs: endpoint and the env var holding the key. None = the provider's default.
    api_base_url: str | None = None
    api_key_env: str | None = None
    temperature: float | None = 0.0
    max_tokens: int = 1024
    timeout_s: float = 180.0
    seed: int = 42
    # Retries on rate limits (HTTP 429) and server errors, honouring Retry-After.
    max_retries: int = Field(default=5, ge=0, le=10)


class FaithfulnessConfig(BaseModel):
    enabled: bool = True
    # "llm" = LLM-as-judge (FR-24); "nli" = a local NLI cross-encoder, no LLM calls (FR-27).
    checker: Literal["llm", "nli"] = "llm"
    nli_model: str = "cross-encoder/nli-deberta-v3-xsmall"
    # Entailment probability needed for `supported` / `partially_supported` (NLI only).
    nli_supported: float = Field(default=0.5, ge=0.0, le=1.0)
    nli_partial: float = Field(default=0.2, ge=0.0, le=1.0)
    # Optional separate judge model, so the generator does not grade its own answers.
    # Unset fields fall back to the `llm` section.
    provider: LLMProvider | None = None
    model: str | None = None

    def judge_llm_config(self, base: LLMConfig) -> LLMConfig:
        update = {k: v for k, v in {"provider": self.provider, "model": self.model}.items() if v}
        return base.model_copy(update=update)


class OcrConfig(BaseModel):
    # OCR for PDF pages without a text layer (FR-5). Needs `pip install -e ".[ocr]"` and the
    # Tesseract binary; when off or unavailable, scanned PDFs are flagged `no_text_layer`.
    enabled: bool = False
    language: str = "eng"  # Tesseract language code(s), e.g. "eng+deu"
    dpi: int = Field(default=200, ge=72, le=600)
    max_pages: int = Field(default=200, ge=1)  # pages OCR'd per document
    timeout_s: float = Field(default=60.0, gt=0)  # per page


class ApiConfig(BaseModel):
    # Browser origins allowed to call the API (the Next.js UI in web/ runs on :3000).
    cors_origins: list[str] = Field(
        default_factory=lambda: ["http://localhost:3000", "http://127.0.0.1:3000"]
    )


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="SCHOLARRAG_", env_nested_delimiter="__", extra="ignore"
    )

    paths: PathsConfig = PathsConfig()
    chunking: ChunkingConfig = ChunkingConfig()
    embedding: EmbeddingConfig = EmbeddingConfig()
    index: IndexConfig = IndexConfig()
    retrieval: RetrievalConfig = RetrievalConfig()
    rerank: RerankConfig = RerankConfig()
    llm: LLMConfig = LLMConfig()
    faithfulness: FaithfulnessConfig = FaithfulnessConfig()
    ocr: OcrConfig = OcrConfig()
    api: ApiConfig = ApiConfig()
    seed: int = 42

    @classmethod
    def settings_customise_sources(
        cls,
        settings_cls: type[BaseSettings],
        init_settings: PydanticBaseSettingsSource,
        env_settings: PydanticBaseSettingsSource,
        dotenv_settings: PydanticBaseSettingsSource,
        file_secret_settings: PydanticBaseSettingsSource,
    ) -> tuple[PydanticBaseSettingsSource, ...]:
        yaml_path = os.environ.get("SCHOLARRAG_CONFIG", str(DEFAULT_CONFIG_PATH))
        sources: list[PydanticBaseSettingsSource] = [init_settings, env_settings]
        if Path(yaml_path).is_file():
            sources.append(YamlConfigSettingsSource(settings_cls, yaml_file=yaml_path))
        return tuple(sources)

    def to_yaml(self) -> str:
        """Full resolved config, for run snapshots (FR-37)."""
        return yaml.safe_dump(self.model_dump(mode="json"), sort_keys=False)


def _deep_merge(base: dict[str, Any], extra: dict[str, Any]) -> dict[str, Any]:
    out = dict(base)
    for key, value in extra.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = _deep_merge(out[key], value)
        else:
            out[key] = value
    return out


def with_overrides(settings: Settings, overrides: dict[str, Any]) -> Settings:
    """A copy of `settings` with nested overrides applied and re-validated."""
    return Settings.model_validate(_deep_merge(settings.model_dump(), overrides))


def load_dotenv(path: Path = Path(".env")) -> list[str]:
    """Read KEY=VALUE lines from .env into the environment (API keys, SCHOLARRAG_* settings).
    Variables already set in the real environment win. Returns the keys it set."""
    if os.environ.get("SCHOLARRAG_NO_DOTENV") or not path.is_file():
        return []
    added = []
    for raw in path.read_text().splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.removeprefix("export ").split("=", 1)
        key, value = key.strip(), value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
            value = value[1:-1]
        elif " #" in value:
            value = value.split(" #", 1)[0].rstrip()
        if key and key not in os.environ:
            os.environ[key] = value
            added.append(key)
    return added


def load_settings(
    config_path: Path | str | None = None, overrides: dict[str, Any] | None = None
) -> Settings:
    """Load settings. `overrides` is a nested dict, e.g. {"retrieval": {"top_k": 8}}.

    Nested sections given as overrides are merged on top of YAML + env values,
    so overriding one field does not reset its siblings.
    """
    load_dotenv()
    if config_path is not None:
        os.environ["SCHOLARRAG_CONFIG"] = str(config_path)
    if not overrides:
        return Settings()
    base = Settings().model_dump()
    return Settings.model_validate(_deep_merge(base, overrides))
