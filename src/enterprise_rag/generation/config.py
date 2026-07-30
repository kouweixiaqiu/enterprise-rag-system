"""Strict configuration for the fixed OpenRouter generation baseline."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import tomllib
from typing import Any


DEFAULT_CONFIG = Path("configs/generation.toml")


@dataclass(frozen=True)
class GenerationConfig:
    raw: dict[str, Any]
    path: Path

    def fingerprint(self) -> str:
        return hashlib.sha256(
            json.dumps(self.raw, sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest()

    def section(self, name: str) -> dict[str, Any]:
        return self.raw[name]

    @property
    def inputs(self) -> dict[str, Path]:
        return {key: Path(value) for key, value in self.raw["inputs"].items()}

    @property
    def outputs(self) -> dict[str, Any]:
        output = dict(self.raw["outputs"])
        output["directory"] = Path(output["directory"])
        return output


def load_generation_config(path: Path = DEFAULT_CONFIG) -> GenerationConfig:
    with path.open("rb") as stream:
        raw = tomllib.load(stream)
    required = {"retrieval", "provider", "model", "inputs", "outputs", "upstream"}
    if set(raw) != required:
        raise ValueError(f"generation config sections must be {sorted(required)}")
    expected = {
        ("retrieval", "method"): "dense",
        ("retrieval", "context_document_top_k"): 5,
        ("retrieval", "chunks_per_document"): 1,
        ("retrieval", "context_order"): "dense_document_rank",
        ("provider", "name"): "openrouter",
        ("provider", "base_url"): "https://openrouter.ai/api/v1",
        ("provider", "implementation"): "openai-python",
        ("provider", "api"): "chat.completions",
        ("provider", "api_key_environment"): "OPENROUTER_API_KEY",
        ("provider", "require_parameters"): True,
        ("provider", "timeout_seconds"): 60,
        ("provider", "max_attempts"): 3,
        ("model", "model_id"): "deepseek/deepseek-chat-v3.1",
        ("model", "temperature"): 0.0,
        ("model", "seed"): 42,
        ("model", "max_tokens"): 512,
        ("model", "n"): 1,
        ("model", "stream"): False,
        ("model", "response_format"): "json_schema",
    }
    for (section, key), value in expected.items():
        if raw.get(section, {}).get(key) != value:
            raise ValueError(f"{section}.{key} must be {value!r}")
    if any(
        Path(value).name != value
        for key, value in raw["outputs"].items()
        if key != "directory"
    ):
        raise ValueError("output names must be plain filenames")
    serialized = json.dumps(raw, sort_keys=True)
    if "OPENROUTER_API_KEY" not in serialized or "sk-" in serialized:
        raise ValueError("configuration must name, but never contain, the API key")
    return GenerationConfig(raw=raw, path=path)
