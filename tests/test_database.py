from __future__ import annotations

from pathlib import Path

import pytest
from sqlalchemy import delete, select, text
from sqlalchemy.exc import IntegrityError

from enterprise_rag.db import (
    Base,
    Document,
    DocumentChunk,
    IndexSnapshot,
    IngestionJob,
    create_database_engine,
    create_session_factory,
)
from enterprise_rag.service.config import DatabaseSettings, load_service_settings


def _settings(database_path: Path) -> DatabaseSettings:
    return DatabaseSettings(
        url=f"sqlite:///{database_path}",
        echo=False,
        busy_timeout_ms=4321,
        foreign_keys=True,
        wal=True,
    )


def _document(document_id: str = "document-1", status: str = "uploaded") -> Document:
    return Document(
        id=document_id,
        original_filename="manual.txt",
        stored_path=f"uploads/{document_id}.txt",
        media_type="text/plain",
        size_bytes=12,
        sha256="a" * 64,
        status=status,
        extracted_text="example text",
    )


def test_service_config_loads_without_opening_database(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    database_path = tmp_path / "not-created.db"
    config_path = tmp_path / "service.toml"
    config_path.write_text(
        "\n".join(
            (
                "[service]",
                'host = "127.0.0.1"',
                "port = 9000",
                "[database]",
                f'url = "sqlite:///{database_path}"',
                "echo = false",
                "busy_timeout_ms = 5000",
                "foreign_keys = true",
                "wal = true",
                "[storage]",
                'upload_directory = "data/runtime/uploads"',
                "max_upload_bytes = 20",
                "read_chunk_bytes = 4",
                "[runtime]",
                'index_directory = "artifacts/runtime"',
                'dense_config = "configs/dense.toml"',
                'sparse_config = "configs/sparse_hybrid.toml"',
                'reranker_config = "configs/reranker.toml"',
                'generation_config = "configs/generation.toml"',
                'retrieval_config = "configs/retrieval.toml"',
                "[worker]",
                "queue_size = 10",
            )
        ),
        encoding="utf-8",
    )
    monkeypatch.delenv("ENTERPRISE_RAG_DATABASE_URL", raising=False)

    settings = load_service_settings(config_path)

    assert settings.database.url.endswith("not-created.db")
    assert settings.port == 9000
    assert not database_path.exists()


def test_sqlite_connection_enables_foreign_keys_wal_and_timeout(tmp_path: Path) -> None:
    engine = create_database_engine(_settings(tmp_path / "runtime.db"))
    with engine.connect() as connection:
        assert connection.scalar(text("PRAGMA foreign_keys")) == 1
        assert connection.scalar(text("PRAGMA journal_mode")) == "wal"
        assert connection.scalar(text("PRAGMA busy_timeout")) == 4321
    engine.dispose()


def test_models_enforce_constraints_and_cascade_children(tmp_path: Path) -> None:
    engine = create_database_engine(_settings(tmp_path / "models.db"))
    Base.metadata.create_all(engine)
    factory = create_session_factory(engine)

    with factory.begin() as session:
        session.add(_document())
        session.add(
            DocumentChunk(
                id="chunk-1",
                document_id="document-1",
                chunk_index=0,
                text="example",
                start_char=0,
                end_char=7,
                source_file="manual.txt",
            )
        )
        session.add(
            IngestionJob(
                id="job-1",
                document_id="document-1",
                status="queued",
                stage="uploaded",
                attempt_count=0,
            )
        )

    with factory.begin() as session:
        session.execute(delete(Document).where(Document.id == "document-1"))

    with factory() as session:
        assert session.scalar(select(DocumentChunk.id)) is None
        assert session.scalar(select(IngestionJob.id)) is None

    with pytest.raises(IntegrityError):
        with factory.begin() as session:
            session.add(_document(document_id="bad-document", status="unknown"))

    engine.dispose()


def test_only_one_index_snapshot_can_be_active(tmp_path: Path) -> None:
    engine = create_database_engine(_settings(tmp_path / "snapshots.db"))
    Base.metadata.create_all(engine)
    factory = create_session_factory(engine)

    with factory.begin() as session:
        session.add_all(
            [
                IndexSnapshot(
                    id="snapshot-1",
                    version=1,
                    status="ready",
                    document_count=0,
                    chunk_count=0,
                    is_active=True,
                ),
                IndexSnapshot(
                    id="snapshot-2",
                    version=2,
                    status="ready",
                    document_count=0,
                    chunk_count=0,
                    is_active=False,
                ),
            ]
        )

    with pytest.raises(IntegrityError):
        with factory.begin() as session:
            session.add(
                IndexSnapshot(
                    id="snapshot-3",
                    version=3,
                    status="ready",
                    document_count=0,
                    chunk_count=0,
                    is_active=True,
                )
            )

    engine.dispose()


def test_database_engine_rejects_non_sqlite_url() -> None:
    settings = DatabaseSettings(
        url="postgresql://localhost/example",
        echo=False,
        busy_timeout_ms=5000,
        foreign_keys=True,
        wal=True,
    )
    with pytest.raises(ValueError, match="must use SQLite"):
        create_database_engine(settings)
