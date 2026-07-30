"""Configuration shared by TechQA acquisition and preparation."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import tomllib


@dataclass(frozen=True)
class TechQAConfig:
    repository: str
    revision: str
    license: str
    files: tuple[str, ...]
    raw_dir: Path
    processed_dir: Path


def load_techqa_config(path: Path) -> TechQAConfig:
    """Load and validate the checked-in TechQA source configuration."""
    with path.open("rb") as stream:
        payload = tomllib.load(stream)

    source = payload.get("source")
    paths = payload.get("paths")
    if not isinstance(source, dict) or not isinstance(paths, dict):
        raise ValueError("config must contain [source] and [paths] tables")

    files = source.get("files")
    if not isinstance(files, list) or not files or not all(
        isinstance(item, str) and item for item in files
    ):
        raise ValueError("source.files must be a non-empty list of paths")

    return TechQAConfig(
        repository=_required_string(source, "repository"),
        revision=_required_string(source, "revision"),
        license=_required_string(source, "license"),
        files=tuple(files),
        raw_dir=Path(_required_string(paths, "raw_dir")),
        processed_dir=Path(_required_string(paths, "processed_dir")),
    )


def _required_string(values: dict, key: str) -> str:
    value = values.get(key)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{key} must be a non-empty string")
    return value
