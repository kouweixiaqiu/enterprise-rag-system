from __future__ import annotations

from dataclasses import dataclass

from alembic.migration import MigrationContext
from sqlalchemy import Engine, inspect
from sqlalchemy.orm import Session, sessionmaker

from enterprise_rag.ingestion.jobs import IngestionWorker
from enterprise_rag.ingestion.service import IngestionService
from enterprise_rag.runtime.snapshot import SnapshotManager
from enterprise_rag.service.rag import RagService
from enterprise_rag.service.search import SearchService


EXPECTED_TABLES = {
    "documents",
    "document_chunks",
    "ingestion_jobs",
    "index_snapshots",
}


@dataclass
class Components:
    engine: Engine
    session_factory: sessionmaker[Session]
    snapshot_manager: SnapshotManager
    ingestion_service: IngestionService
    worker: IngestionWorker
    search_service: SearchService
    rag_service: RagService


def database_revision(engine: Engine) -> str | None:
    with engine.connect() as connection:
        tables = set(inspect(connection).get_table_names())
        if not EXPECTED_TABLES.issubset(tables):
            return None
        return MigrationContext.configure(connection).get_current_revision()
