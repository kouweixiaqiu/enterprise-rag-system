"""Strict configuration for the fixed reranker."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import tomllib
from typing import Any


DEFAULT_CONFIG = Path("configs/reranker.toml")


@dataclass(frozen=True)
class RerankerConfig:
    raw: dict[str, Any]
    path: Path

    def fingerprint(self) -> str:
        return hashlib.sha256(
            json.dumps(self.raw, sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest()

    @property
    def model(self) -> dict[str, Any]:
        return self.raw["model"]

    @property
    def tokenizer(self) -> dict[str, Any]:
        return self.raw["tokenizer"]

    @property
    def inference(self) -> dict[str, Any]:
        return self.raw["inference"]

    @property
    def evaluation(self) -> dict[str, Any]:
        return self.raw["evaluation"]

    @property
    def inputs(self) -> dict[str, Path]:
        return {k: Path(v) for k, v in self.raw["inputs"].items()}

    @property
    def outputs(self) -> dict[str, Any]:
        value = dict(self.raw["outputs"])
        value["directory"] = Path(value["directory"])
        value["model_cache"] = Path(value["model_cache"])
        return value

    @property
    def validation(self) -> dict[str, int]:
        return self.raw["validation"]


def load_reranker_config(path: Path = DEFAULT_CONFIG) -> RerankerConfig:
    with path.open("rb") as stream:
        raw = tomllib.load(stream)
    required = {
        "model", "tokenizer", "inference", "evaluation",
        "inputs", "outputs", "validation",
    }
    if set(raw) != required:
        raise ValueError(f"reranker config sections must be {sorted(required)}")
    expected = {
        ("model", "implementation"): "huggingface-transformers",
        ("model", "model_id"): "BAAI/bge-reranker-base",
        ("model", "model_revision"): "75bc78764e5eeb49e6a4a085e65eb2985ce82320",
        ("model", "license"): "MIT",
        ("model", "backend"): "pytorch",
        ("model", "device"): "cuda",
        ("model", "dtype"): "float32",
        ("model", "trust_remote_code"): False,
        ("model", "attention_implementation"): "eager",
        ("tokenizer", "max_length"): 512,
        ("tokenizer", "truncation"): "longest_first",
        ("tokenizer", "truncation_side"): "right",
        ("tokenizer", "padding"): "longest",
        ("inference", "batch_size"): 8,
        ("inference", "candidate_top_k"): 20,
        ("inference", "seed"): 42,
        ("inference", "score"): "raw_model_logit",
        ("inference", "sigmoid_normalization"): False,
    }
    for (section, key), value in expected.items():
        if raw.get(section, {}).get(key) != value:
            raise ValueError(f"{section}.{key} must be {value!r}")
    revision = raw["model"]["model_revision"]
    if len(revision) != 40:
        raise ValueError("model_revision must be a full SHA")
    for name, value in raw["outputs"].items():
        if name not in {"directory", "model_cache"} and Path(value).name != value:
            raise ValueError("output names must be plain filenames")
    return RerankerConfig(raw=raw, path=path)
