"""Configuration for the retrieval data build."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import tomllib


DEFAULT_CONFIG = Path("configs/retrieval.toml")


@dataclass(frozen=True)
class ChunkingConfig:
    chunker_version: str
    target_chars: int
    max_chars: int
    overlap_chars: int

    def __post_init__(self) -> None:
        if not self.chunker_version.strip():
            raise ValueError("chunker_version must not be blank")
        if self.target_chars <= 0:
            raise ValueError("target_chars must be positive")
        if self.max_chars < self.target_chars:
            raise ValueError("max_chars must be at least target_chars")
        if not 0 < self.overlap_chars < self.target_chars:
            raise ValueError(
                "overlap_chars must be positive and smaller than target_chars"
            )

    def as_dict(self) -> dict[str, int | str]:
        return {
            "chunker_version": self.chunker_version,
            "target_chars": self.target_chars,
            "max_chars": self.max_chars,
            "overlap_chars": self.overlap_chars,
        }

    def fingerprint(self) -> str:
        payload = json.dumps(
            self.as_dict(),
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
        return hashlib.sha256(payload).hexdigest()


@dataclass(frozen=True)
class InputPaths:
    documents: Path
    questions: Path
    manifest: Path


@dataclass(frozen=True)
class OutputPaths:
    directory: Path
    chunks: str
    questions: str
    manifest: str

    def __post_init__(self) -> None:
        for name, value in (
            ("chunks", self.chunks),
            ("questions", self.questions),
            ("manifest", self.manifest),
        ):
            if not value or Path(value).name != value:
                raise ValueError(f"outputs.{name} must be a plain filename")
        if len({self.chunks, self.questions, self.manifest}) != 3:
            raise ValueError("output filenames must be distinct")

    @property
    def chunks_path(self) -> Path:
        return self.directory / self.chunks

    @property
    def questions_path(self) -> Path:
        return self.directory / self.questions

    @property
    def manifest_path(self) -> Path:
        return self.directory / self.manifest


@dataclass(frozen=True)
class ValidationConfig:
    expected_documents: int
    expected_train_questions: int
    expected_dev_questions: int

    def __post_init__(self) -> None:
        for field_name, value in (
            ("expected_documents", self.expected_documents),
            ("expected_train_questions", self.expected_train_questions),
            ("expected_dev_questions", self.expected_dev_questions),
        ):
            if value < 0:
                raise ValueError(f"{field_name} must be non-negative")


@dataclass(frozen=True)
class RetrievalConfig:
    inputs: InputPaths
    outputs: OutputPaths
    chunking: ChunkingConfig
    validation: ValidationConfig


def _table(payload: dict, name: str) -> dict:
    value = payload.get(name)
    if not isinstance(value, dict):
        raise ValueError(f"config must contain [{name}]")
    return value


def _string(table: dict, key: str) -> str:
    value = table.get(key)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{key} must be a non-empty string")
    return value


def _integer(table: dict, key: str) -> int:
    value = table.get(key)
    if not isinstance(value, int) or isinstance(value, bool):
        raise ValueError(f"{key} must be an integer")
    return value


def load_retrieval_config(path: Path = DEFAULT_CONFIG) -> RetrievalConfig:
    with path.open("rb") as stream:
        payload = tomllib.load(stream)

    inputs = _table(payload, "inputs")
    outputs = _table(payload, "outputs")
    chunking = _table(payload, "chunking")
    validation = _table(payload, "validation")
    return RetrievalConfig(
        inputs=InputPaths(
            documents=Path(_string(inputs, "documents")),
            questions=Path(_string(inputs, "questions")),
            manifest=Path(_string(inputs, "manifest")),
        ),
        outputs=OutputPaths(
            directory=Path(_string(outputs, "directory")),
            chunks=_string(outputs, "chunks"),
            questions=_string(outputs, "questions"),
            manifest=_string(outputs, "manifest"),
        ),
        chunking=ChunkingConfig(
            chunker_version=_string(chunking, "chunker_version"),
            target_chars=_integer(chunking, "target_chars"),
            max_chars=_integer(chunking, "max_chars"),
            overlap_chars=_integer(chunking, "overlap_chars"),
        ),
        validation=ValidationConfig(
            expected_documents=_integer(validation, "expected_documents"),
            expected_train_questions=_integer(
                validation,
                "expected_train_questions",
            ),
            expected_dev_questions=_integer(
                validation,
                "expected_dev_questions",
            ),
        ),
    )
