from __future__ import annotations

from pathlib import Path

from alembic import command
from alembic.config import Config
from alembic.migration import MigrationContext
from sqlalchemy import create_engine, inspect


PROJECT_ROOT = Path(__file__).resolve().parents[1]
EXPECTED_TABLES = {
    "documents",
    "document_chunks",
    "ingestion_jobs",
    "index_snapshots",
}


def _alembic_config(database_path: Path) -> Config:
    config = Config(str(PROJECT_ROOT / "alembic.ini"))
    config.set_main_option("script_location", str(PROJECT_ROOT / "alembic"))
    config.set_main_option("sqlalchemy.url", f"sqlite:///{database_path}")
    return config


def _schema_snapshot(database_path: Path) -> dict[str, object]:
    engine = create_engine(f"sqlite:///{database_path}")
    inspector = inspect(engine)
    tables = set(inspector.get_table_names()) - {"alembic_version"}
    snapshot: dict[str, object] = {
        "tables": tables,
        "columns": {
            table: {column["name"] for column in inspector.get_columns(table)}
            for table in EXPECTED_TABLES
        },
        "indexes": {
            table: {
                index["name"]: index["unique"]
                for index in inspector.get_indexes(table)
            }
            for table in EXPECTED_TABLES
        },
        "unique_constraints": {
            table: {
                constraint["name"]: tuple(constraint["column_names"])
                for constraint in inspector.get_unique_constraints(table)
            }
            for table in EXPECTED_TABLES
        },
        "checks": {
            table: {constraint["name"] for constraint in inspector.get_check_constraints(table)}
            for table in EXPECTED_TABLES
        },
        "foreign_keys": {
            table: inspector.get_foreign_keys(table)
            for table in ("document_chunks", "ingestion_jobs")
        },
    }
    with engine.connect() as connection:
        snapshot["revision"] = MigrationContext.configure(connection).get_current_revision()
    engine.dispose()
    return snapshot


def _assert_runtime_schema(snapshot: dict[str, object]) -> None:
    assert snapshot["tables"] == EXPECTED_TABLES
    assert snapshot["revision"] == "0001_runtime_schema"

    columns = snapshot["columns"]
    assert columns["documents"] == {
        "id",
        "original_filename",
        "stored_path",
        "media_type",
        "size_bytes",
        "sha256",
        "status",
        "extracted_text",
        "error_message",
        "created_at",
        "updated_at",
    }
    assert columns["document_chunks"] == {
        "id",
        "document_id",
        "chunk_index",
        "text",
        "start_char",
        "end_char",
        "source_file",
        "created_at",
    }
    assert columns["ingestion_jobs"] == {
        "id",
        "document_id",
        "status",
        "stage",
        "attempt_count",
        "error_message",
        "started_at",
        "finished_at",
        "created_at",
        "updated_at",
    }
    assert columns["index_snapshots"] == {
        "id",
        "version",
        "status",
        "document_count",
        "chunk_count",
        "dense_index_path",
        "dense_index_sha256",
        "dense_mapping_path",
        "dense_mapping_sha256",
        "sparse_index_path",
        "sparse_index_sha256",
        "dense_config_fingerprint",
        "sparse_config_fingerprint",
        "is_active",
        "activated_at",
        "error_message",
        "created_at",
        "updated_at",
    }

    indexes = snapshot["indexes"]
    assert indexes["documents"] == {
        "ix_documents_sha256": 0,
        "ix_documents_status": 0,
    }
    assert indexes["document_chunks"] == {"ix_document_chunks_document_id": 0}
    assert indexes["ingestion_jobs"] == {
        "ix_ingestion_jobs_document_id": 0,
        "ix_ingestion_jobs_status": 0,
    }
    assert indexes["index_snapshots"] == {
        "ix_index_snapshots_status": 0,
        "uq_index_snapshots_single_active": 1,
    }

    unique_constraints = snapshot["unique_constraints"]
    assert unique_constraints["documents"] == {
        "uq_documents_stored_path": ("stored_path",),
    }
    assert unique_constraints["document_chunks"] == {
        "uq_document_chunks_document_chunk_index": ("document_id", "chunk_index"),
    }
    assert unique_constraints["ingestion_jobs"] == {}
    assert unique_constraints["index_snapshots"] == {
        "uq_index_snapshots_version": ("version",),
    }

    checks = snapshot["checks"]
    assert "ck_documents_status" in checks["documents"]
    assert "ck_document_chunks_valid_char_range" in checks["document_chunks"]
    assert "ck_ingestion_jobs_status" in checks["ingestion_jobs"]
    assert "ck_index_snapshots_is_active_boolean" in checks["index_snapshots"]

    foreign_keys = snapshot["foreign_keys"]
    for table in ("document_chunks", "ingestion_jobs"):
        assert len(foreign_keys[table]) == 1
        foreign_key = foreign_keys[table][0]
        assert foreign_key["referred_table"] == "documents"
        assert foreign_key["options"]["ondelete"] == "CASCADE"


def test_explicit_migration_upgrade_downgrade_upgrade_roundtrip(tmp_path: Path) -> None:
    database_path = tmp_path / "migration-roundtrip.db"
    config = _alembic_config(database_path)

    command.upgrade(config, "head")
    first_snapshot = _schema_snapshot(database_path)
    _assert_runtime_schema(first_snapshot)

    command.downgrade(config, "base")
    downgraded_engine = create_engine(f"sqlite:///{database_path}")
    downgraded_tables = set(inspect(downgraded_engine).get_table_names())
    downgraded_engine.dispose()
    assert downgraded_tables <= {"alembic_version"}

    command.upgrade(config, "head")
    second_snapshot = _schema_snapshot(database_path)
    _assert_runtime_schema(second_snapshot)
    assert second_snapshot == first_snapshot

    command.check(config)
