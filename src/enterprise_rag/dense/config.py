"""Configuration contract for the fixed dense baseline."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path
import tomllib
from typing import Any


DEFAULT_CONFIG = Path("configs/dense.toml")


@dataclass(frozen=True)
class ModelConfig:
    model_id: str
    model_revision: str
    license: str
    query_instruction: str
    normalize_embeddings: bool
    device: str
    batch_size: int
    max_seq_length: int
    expected_dimension: int


@dataclass(frozen=True)
class IndexConfig:
    index_type: str
    metric: str


@dataclass(frozen=True)
class EvaluationConfig:
    recall_at: tuple[int, ...]
    top_document_ids: int


@dataclass(frozen=True)
class InputPaths:
    chunks: Path
    questions: Path
    retrieval_manifest: Path


@dataclass(frozen=True)
class OutputPaths:
    index_directory: Path
    model_cache: Path
    index: str
    vectors: str
    row_mapping: str
    manifest: str
    evaluation_directory: Path
    evaluation_summary: str
    evaluation_results: str

    def path(self, name: str) -> Path:
        base = (
            self.evaluation_directory
            if name in {"evaluation_summary", "evaluation_results"}
            else self.index_directory
        )
        return base / getattr(self, name)


@dataclass(frozen=True)
class ValidationConfig:
    expected_chunks: int
    expected_questions: int


@dataclass(frozen=True)
class DenseConfig:
    model: ModelConfig
    index: IndexConfig
    evaluation: EvaluationConfig
    inputs: InputPaths
    outputs: OutputPaths
    validation: ValidationConfig

    def fingerprint_payload(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["evaluation"]["recall_at"] = list(self.evaluation.recall_at)
        for section in ("inputs", "outputs"):
            payload[section] = {
                key: str(value) if isinstance(value, Path) else value
                for key, value in payload[section].items()
            }
        return payload

    def fingerprint(self) -> str:
        encoded = json.dumps(
            self.fingerprint_payload(), sort_keys=True, separators=(",", ":")
        ).encode()
        return hashlib.sha256(encoded).hexdigest()


def _table(payload: dict[str, Any], name: str) -> dict[str, Any]:
    value = payload.get(name)
    if not isinstance(value, dict):
        raise ValueError(f"config must contain [{name}]")
    return value


def _str(table: dict[str, Any], key: str, *, allow_empty: bool = False) -> str:
    value = table.get(key)
    if not isinstance(value, str) or (not allow_empty and not value.strip()):
        raise ValueError(f"{key} must be a string")
    return value


def _int(table: dict[str, Any], key: str) -> int:
    value = table.get(key)
    if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
        raise ValueError(f"{key} must be a positive integer")
    return value


def load_dense_config(path: Path = DEFAULT_CONFIG) -> DenseConfig:
    with path.open("rb") as stream:
        raw = tomllib.load(stream)
    model, index = _table(raw, "model"), _table(raw, "index")
    evaluation = _table(raw, "evaluation")
    inputs, outputs = _table(raw, "inputs"), _table(raw, "outputs")
    validation = _table(raw, "validation")
    revision = _str(model, "model_revision")
    if len(revision) != 40 or any(c not in "0123456789abcdef" for c in revision):
        raise ValueError("model_revision must be a full lowercase 40-character SHA")
    if model.get("normalize_embeddings") is not True:
        raise ValueError("normalize_embeddings must be true")
    if _str(index, "index_type") != "IndexFlatIP":
        raise ValueError("only IndexFlatIP is supported")
    recalls = evaluation.get("recall_at")
    if not isinstance(recalls, list) or not recalls or any(
        not isinstance(k, int) or isinstance(k, bool) or k <= 0 for k in recalls
    ):
        raise ValueError("recall_at must be a non-empty list of positive integers")
    config = DenseConfig(
        model=ModelConfig(
            model_id=_str(model, "model_id"),
            model_revision=revision,
            license=_str(model, "license"),
            query_instruction=_str(model, "query_instruction"),
            normalize_embeddings=True,
            device=_str(model, "device"),
            batch_size=_int(model, "batch_size"),
            max_seq_length=_int(model, "max_seq_length"),
            expected_dimension=_int(model, "expected_dimension"),
        ),
        index=IndexConfig(
            index_type="IndexFlatIP",
            metric=_str(index, "metric"),
        ),
        evaluation=EvaluationConfig(
            recall_at=tuple(recalls),
            top_document_ids=_int(evaluation, "top_document_ids"),
        ),
        inputs=InputPaths(
            chunks=Path(_str(inputs, "chunks")),
            questions=Path(_str(inputs, "questions")),
            retrieval_manifest=Path(_str(inputs, "retrieval_manifest")),
        ),
        outputs=OutputPaths(
            index_directory=Path(_str(outputs, "index_directory")),
            model_cache=Path(_str(outputs, "model_cache")),
            index=_str(outputs, "index"),
            vectors=_str(outputs, "vectors"),
            row_mapping=_str(outputs, "row_mapping"),
            manifest=_str(outputs, "manifest"),
            evaluation_directory=Path(_str(outputs, "evaluation_directory")),
            evaluation_summary=_str(outputs, "evaluation_summary"),
            evaluation_results=_str(outputs, "evaluation_results"),
        ),
        validation=ValidationConfig(
            expected_chunks=_int(validation, "expected_chunks"),
            expected_questions=_int(validation, "expected_questions"),
        ),
    )
    output_names = [
        config.outputs.index,
        config.outputs.vectors,
        config.outputs.row_mapping,
        config.outputs.manifest,
        config.outputs.evaluation_summary,
        config.outputs.evaluation_results,
    ]
    if any(Path(name).name != name for name in output_names):
        raise ValueError("output filenames must be plain filenames")
    return config
