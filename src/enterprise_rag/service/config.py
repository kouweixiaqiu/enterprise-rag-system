from __future__ import annotations

import os
import tomllib
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping


DEFAULT_CONFIG_PATH = Path("configs/service.toml")
DATABASE_URL_ENV = "ENTERPRISE_RAG_DATABASE_URL"


@dataclass(frozen=True)
class DatabaseSettings:
    url: str
    echo: bool
    busy_timeout_ms: int
    foreign_keys: bool
    wal: bool


@dataclass(frozen=True)
class StorageSettings:
    upload_directory: Path
    max_upload_bytes: int
    read_chunk_bytes: int


@dataclass(frozen=True)
class RuntimeSettings:
    index_directory: Path
    dense_config: Path
    sparse_config: Path
    reranker_config: Path
    generation_config: Path
    retrieval_config: Path


@dataclass(frozen=True)
class ServiceSettings:
    host: str
    port: int
    database: DatabaseSettings
    storage: StorageSettings
    runtime: RuntimeSettings
    queue_size: int


def _require_table(config: Mapping[str, Any], key: str) -> Mapping[str, Any]:
    value = config.get(key)
    if not isinstance(value, dict):
        raise ValueError(f"missing or invalid [{key}] table")
    return value


def load_service_settings(path: Path | str = DEFAULT_CONFIG_PATH) -> ServiceSettings:
    config_path = Path(path)
    try:
        with config_path.open("rb") as handle:
            raw = tomllib.load(handle)
    except FileNotFoundError as exc:
        raise ValueError(f"service config not found: {config_path}") from exc

    service = _require_table(raw, "service")
    database = _require_table(raw, "database")
    storage = _require_table(raw, "storage")
    runtime = _require_table(raw, "runtime")
    worker = _require_table(raw, "worker")
    database_url = os.environ.get(DATABASE_URL_ENV, database.get("url"))
    if not isinstance(database_url, str) or not database_url.strip():
        raise ValueError("database.url must be a non-empty string")

    port = service.get("port")
    timeout = database.get("busy_timeout_ms")
    if not isinstance(port, int) or isinstance(port, bool) or not 1 <= port <= 65535:
        raise ValueError("service.port must be an integer between 1 and 65535")
    if not isinstance(timeout, int) or isinstance(timeout, bool) or timeout < 0:
        raise ValueError("database.busy_timeout_ms must be a non-negative integer")

    host = service.get("host")
    if not isinstance(host, str) or not host.strip():
        raise ValueError("service.host must be a non-empty string")

    boolean_values: dict[str, bool] = {}
    for key in ("echo", "foreign_keys", "wal"):
        value = database.get(key)
        if not isinstance(value, bool):
            raise ValueError(f"database.{key} must be a boolean")
        boolean_values[key] = value

    def positive_integer(table: Mapping[str, Any], key: str) -> int:
        value = table.get(key)
        if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
            raise ValueError(f"{key} must be a positive integer")
        return value

    def path_value(table: Mapping[str, Any], key: str) -> Path:
        value = table.get(key)
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"{key} must be a non-empty path")
        return Path(value)

    return ServiceSettings(
        host=host,
        port=port,
        database=DatabaseSettings(
            url=database_url,
            echo=boolean_values["echo"],
            busy_timeout_ms=timeout,
            foreign_keys=boolean_values["foreign_keys"],
            wal=boolean_values["wal"],
        ),
        storage=StorageSettings(
            upload_directory=path_value(storage, "upload_directory"),
            max_upload_bytes=positive_integer(storage, "max_upload_bytes"),
            read_chunk_bytes=positive_integer(storage, "read_chunk_bytes"),
        ),
        runtime=RuntimeSettings(
            index_directory=path_value(runtime, "index_directory"),
            dense_config=path_value(runtime, "dense_config"),
            sparse_config=path_value(runtime, "sparse_config"),
            reranker_config=path_value(runtime, "reranker_config"),
            generation_config=path_value(runtime, "generation_config"),
            retrieval_config=path_value(runtime, "retrieval_config"),
        ),
        queue_size=positive_integer(worker, "queue_size"),
    )
