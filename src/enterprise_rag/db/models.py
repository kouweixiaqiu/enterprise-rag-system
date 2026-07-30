from __future__ import annotations

import uuid
from datetime import datetime
from typing import Optional

from sqlalchemy import (
    BigInteger,
    Boolean,
    CheckConstraint,
    DateTime,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
    UniqueConstraint,
    func,
    text,
)
from sqlalchemy.orm import Mapped, mapped_column, relationship

from enterprise_rag.db.base import Base
from enterprise_rag.ingestion.status import (
    DOCUMENT_STATUSES,
    INGESTION_JOB_STAGES,
    INGESTION_JOB_STATUSES,
)
from enterprise_rag.runtime.status import INDEX_SNAPSHOT_STATUSES


def _uuid() -> str:
    return str(uuid.uuid4())


def _sql_values(values: tuple[str, ...]) -> str:
    return ", ".join(f"'{value}'" for value in values)


class TimestampMixin:
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        server_default=func.current_timestamp(),
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        server_default=func.current_timestamp(),
        onupdate=func.current_timestamp(),
    )


class Document(TimestampMixin, Base):
    __tablename__ = "documents"
    __table_args__ = (
        CheckConstraint(
            f"status IN ({_sql_values(DOCUMENT_STATUSES)})",
            name="status",
        ),
        CheckConstraint("size_bytes >= 0", name="size_bytes_nonnegative"),
        CheckConstraint("length(sha256) = 64", name="sha256_length"),
        Index("ix_documents_status", "status"),
        Index("ix_documents_sha256", "sha256"),
    )

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid)
    original_filename: Mapped[str] = mapped_column(String(255), nullable=False)
    stored_path: Mapped[str] = mapped_column(Text, nullable=False, unique=True)
    media_type: Mapped[str] = mapped_column(String(127), nullable=False)
    size_bytes: Mapped[int] = mapped_column(BigInteger, nullable=False)
    sha256: Mapped[str] = mapped_column(String(64), nullable=False)
    status: Mapped[str] = mapped_column(String(32), nullable=False, default="uploaded")
    extracted_text: Mapped[Optional[str]] = mapped_column(Text)
    error_message: Mapped[Optional[str]] = mapped_column(Text)

    chunks: Mapped[list[DocumentChunk]] = relationship(
        back_populates="document",
        cascade="all, delete-orphan",
        passive_deletes=True,
    )
    ingestion_jobs: Mapped[list[IngestionJob]] = relationship(
        back_populates="document",
        cascade="all, delete-orphan",
        passive_deletes=True,
    )


class DocumentChunk(Base):
    __tablename__ = "document_chunks"
    __table_args__ = (
        UniqueConstraint(
            "document_id",
            "chunk_index",
            name="uq_document_chunks_document_chunk_index",
        ),
        CheckConstraint("chunk_index >= 0", name="chunk_index_nonnegative"),
        CheckConstraint("start_char >= 0", name="start_char_nonnegative"),
        CheckConstraint("end_char > start_char", name="valid_char_range"),
        CheckConstraint("length(text) > 0", name="text_nonempty"),
        Index("ix_document_chunks_document_id", "document_id"),
    )

    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    document_id: Mapped[str] = mapped_column(
        String(36),
        ForeignKey("documents.id", ondelete="CASCADE"),
        nullable=False,
    )
    chunk_index: Mapped[int] = mapped_column(Integer, nullable=False)
    text: Mapped[str] = mapped_column(Text, nullable=False)
    start_char: Mapped[int] = mapped_column(Integer, nullable=False)
    end_char: Mapped[int] = mapped_column(Integer, nullable=False)
    source_file: Mapped[str] = mapped_column(Text, nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        server_default=func.current_timestamp(),
    )

    document: Mapped[Document] = relationship(back_populates="chunks")


class IngestionJob(TimestampMixin, Base):
    __tablename__ = "ingestion_jobs"
    __table_args__ = (
        CheckConstraint(
            f"status IN ({_sql_values(INGESTION_JOB_STATUSES)})",
            name="status",
        ),
        CheckConstraint(
            f"stage IN ({_sql_values(INGESTION_JOB_STAGES)})",
            name="stage",
        ),
        CheckConstraint("attempt_count >= 0", name="attempt_count_nonnegative"),
        CheckConstraint(
            "finished_at IS NULL OR started_at IS NULL OR finished_at >= started_at",
            name="valid_execution_times",
        ),
        Index("ix_ingestion_jobs_document_id", "document_id"),
        Index("ix_ingestion_jobs_status", "status"),
    )

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid)
    document_id: Mapped[str] = mapped_column(
        String(36),
        ForeignKey("documents.id", ondelete="CASCADE"),
        nullable=False,
    )
    status: Mapped[str] = mapped_column(String(32), nullable=False, default="queued")
    stage: Mapped[str] = mapped_column(String(32), nullable=False, default="uploaded")
    attempt_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    error_message: Mapped[Optional[str]] = mapped_column(Text)
    started_at: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True))
    finished_at: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True))

    document: Mapped[Document] = relationship(back_populates="ingestion_jobs")


class IndexSnapshot(TimestampMixin, Base):
    __tablename__ = "index_snapshots"
    __table_args__ = (
        CheckConstraint(
            f"status IN ({_sql_values(INDEX_SNAPSHOT_STATUSES)})",
            name="status",
        ),
        CheckConstraint("version > 0", name="version_positive"),
        CheckConstraint("document_count >= 0", name="document_count_nonnegative"),
        CheckConstraint("chunk_count >= 0", name="chunk_count_nonnegative"),
        CheckConstraint("is_active IN (0, 1)", name="is_active_boolean"),
        CheckConstraint(
            "dense_index_sha256 IS NULL OR length(dense_index_sha256) = 64",
            name="dense_index_sha256_length",
        ),
        CheckConstraint(
            "dense_mapping_sha256 IS NULL OR length(dense_mapping_sha256) = 64",
            name="dense_mapping_sha256_length",
        ),
        CheckConstraint(
            "sparse_index_sha256 IS NULL OR length(sparse_index_sha256) = 64",
            name="sparse_index_sha256_length",
        ),
        Index("ix_index_snapshots_status", "status"),
        Index(
            "uq_index_snapshots_single_active",
            "is_active",
            unique=True,
            sqlite_where=text("is_active = 1"),
        ),
    )

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid)
    version: Mapped[int] = mapped_column(Integer, nullable=False, unique=True)
    status: Mapped[str] = mapped_column(String(32), nullable=False, default="building")
    document_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    chunk_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    dense_index_path: Mapped[Optional[str]] = mapped_column(Text)
    dense_index_sha256: Mapped[Optional[str]] = mapped_column(String(64))
    dense_mapping_path: Mapped[Optional[str]] = mapped_column(Text)
    dense_mapping_sha256: Mapped[Optional[str]] = mapped_column(String(64))
    sparse_index_path: Mapped[Optional[str]] = mapped_column(Text)
    sparse_index_sha256: Mapped[Optional[str]] = mapped_column(String(64))
    dense_config_fingerprint: Mapped[Optional[str]] = mapped_column(String(64))
    sparse_config_fingerprint: Mapped[Optional[str]] = mapped_column(String(64))
    is_active: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    activated_at: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True))
    error_message: Mapped[Optional[str]] = mapped_column(Text)
