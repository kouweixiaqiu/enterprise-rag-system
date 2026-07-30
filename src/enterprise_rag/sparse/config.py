"""Configuration for the fixed sparse and hybrid baselines."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path
import tomllib
from typing import Any


DEFAULT_CONFIG = Path("configs/sparse_hybrid.toml")


@dataclass(frozen=True)
class BM25Config:
    implementation: str
    method: str
    k1: float
    b: float
    backend: str
    stemming: bool
    stopword_removal: bool
    license: str


@dataclass(frozen=True)
class TokenizerConfig:
    version: str
    unicode_normalization: str
    lowercase: bool
    regex: str


@dataclass(frozen=True)
class HybridConfig:
    rrf_k: int
    dense_weight: int
    sparse_weight: int


@dataclass(frozen=True)
class EvaluationConfig:
    recall_at: tuple[int, ...]
    top_document_ids: int


@dataclass(frozen=True)
class InputPaths:
    chunks: Path
    questions: Path
    retrieval_manifest: Path
    dense_config: Path
    dense_manifest: Path
    dense_evaluation_summary: Path


@dataclass(frozen=True)
class OutputPaths:
    index_directory: Path
    evaluation_directory: Path
    row_mapping: str
    manifest: str
    bm25_summary: str
    bm25_results: str
    hybrid_summary: str
    hybrid_results: str
    comparison_summary: str

    def index_path(self, filename: str) -> Path:
        return self.index_directory / filename

    def evaluation_path(self, field: str) -> Path:
        return self.evaluation_directory / getattr(self, field)


@dataclass(frozen=True)
class ValidationConfig:
    expected_chunks: int
    expected_questions: int


@dataclass(frozen=True)
class SparseHybridConfig:
    bm25: BM25Config
    tokenizer: TokenizerConfig
    hybrid: HybridConfig
    evaluation: EvaluationConfig
    inputs: InputPaths
    outputs: OutputPaths
    validation: ValidationConfig

    def payload(self) -> dict[str, Any]:
        value = asdict(self)
        value["evaluation"]["recall_at"] = list(self.evaluation.recall_at)
        for section in ("inputs", "outputs"):
            value[section] = {
                key: str(item) if isinstance(item, Path) else item
                for key, item in value[section].items()
            }
        return value

    def fingerprint(self) -> str:
        encoded = json.dumps(
            self.payload(), sort_keys=True, separators=(",", ":")
        ).encode()
        return hashlib.sha256(encoded).hexdigest()


def _table(raw: dict[str, Any], name: str) -> dict[str, Any]:
    value = raw.get(name)
    if not isinstance(value, dict):
        raise ValueError(f"config must contain [{name}]")
    return value


def _string(table: dict[str, Any], key: str) -> str:
    value = table.get(key)
    if not isinstance(value, str) or not value:
        raise ValueError(f"{key} must be a non-empty string")
    return value


def _positive_int(table: dict[str, Any], key: str) -> int:
    value = table.get(key)
    if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
        raise ValueError(f"{key} must be a positive integer")
    return value


def _number(table: dict[str, Any], key: str) -> float:
    value = table.get(key)
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        raise ValueError(f"{key} must be a number")
    return float(value)


def load_sparse_hybrid_config(
    path: Path = DEFAULT_CONFIG,
) -> SparseHybridConfig:
    with path.open("rb") as stream:
        raw = tomllib.load(stream)
    bm25, tokenizer = _table(raw, "bm25"), _table(raw, "tokenizer")
    hybrid, evaluation = _table(raw, "hybrid"), _table(raw, "evaluation")
    inputs, outputs = _table(raw, "inputs"), _table(raw, "outputs")
    validation = _table(raw, "validation")
    fixed = {
        "implementation": "bm25s",
        "method": "robertson",
        "backend": "numpy",
    }
    for key, expected in fixed.items():
        if _string(bm25, key) != expected:
            raise ValueError(f"bm25.{key} must be {expected}")
    if bm25.get("stemming") is not False or bm25.get("stopword_removal") is not False:
        raise ValueError("stemming and stopword_removal must be false")
    if tokenizer.get("lowercase") is not True:
        raise ValueError("tokenizer.lowercase must be true")
    if _string(tokenizer, "unicode_normalization") != "NFKC":
        raise ValueError("tokenizer normalization must be NFKC")
    recalls = evaluation.get("recall_at")
    if not isinstance(recalls, list) or not recalls or any(
        not isinstance(k, int) or isinstance(k, bool) or k <= 0 for k in recalls
    ):
        raise ValueError("recall_at must contain positive integers")
    config = SparseHybridConfig(
        bm25=BM25Config(
            implementation="bm25s",
            method="robertson",
            k1=_number(bm25, "k1"),
            b=_number(bm25, "b"),
            backend="numpy",
            stemming=False,
            stopword_removal=False,
            license=_string(bm25, "license"),
        ),
        tokenizer=TokenizerConfig(
            version=_string(tokenizer, "version"),
            unicode_normalization="NFKC",
            lowercase=True,
            regex=_string(tokenizer, "regex"),
        ),
        hybrid=HybridConfig(
            rrf_k=_positive_int(hybrid, "rrf_k"),
            dense_weight=_positive_int(hybrid, "dense_weight"),
            sparse_weight=_positive_int(hybrid, "sparse_weight"),
        ),
        evaluation=EvaluationConfig(
            recall_at=tuple(recalls),
            top_document_ids=_positive_int(evaluation, "top_document_ids"),
        ),
        inputs=InputPaths(
            chunks=Path(_string(inputs, "chunks")),
            questions=Path(_string(inputs, "questions")),
            retrieval_manifest=Path(_string(inputs, "retrieval_manifest")),
            dense_config=Path(_string(inputs, "dense_config")),
            dense_manifest=Path(_string(inputs, "dense_manifest")),
            dense_evaluation_summary=Path(
                _string(inputs, "dense_evaluation_summary")
            ),
        ),
        outputs=OutputPaths(
            index_directory=Path(_string(outputs, "index_directory")),
            evaluation_directory=Path(_string(outputs, "evaluation_directory")),
            row_mapping=_string(outputs, "row_mapping"),
            manifest=_string(outputs, "manifest"),
            bm25_summary=_string(outputs, "bm25_summary"),
            bm25_results=_string(outputs, "bm25_results"),
            hybrid_summary=_string(outputs, "hybrid_summary"),
            hybrid_results=_string(outputs, "hybrid_results"),
            comparison_summary=_string(outputs, "comparison_summary"),
        ),
        validation=ValidationConfig(
            expected_chunks=_positive_int(validation, "expected_chunks"),
            expected_questions=_positive_int(validation, "expected_questions"),
        ),
    )
    if config.bm25.k1 != 1.5 or config.bm25.b != 0.75:
        raise ValueError("fixed BM25 parameters must be k1=1.5 and b=0.75")
    if config.hybrid != HybridConfig(60, 1, 1):
        raise ValueError("fixed RRF parameters must be k=60 and weights=1")
    filenames = [
        config.outputs.row_mapping,
        config.outputs.manifest,
        config.outputs.bm25_summary,
        config.outputs.bm25_results,
        config.outputs.hybrid_summary,
        config.outputs.hybrid_results,
        config.outputs.comparison_summary,
    ]
    if any(Path(name).name != name for name in filenames):
        raise ValueError("output filenames must be plain filenames")
    return config
