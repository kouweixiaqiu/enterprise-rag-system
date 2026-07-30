"""Create the runtime document, ingestion, and index schema.

Revision ID: 0001_runtime_schema
Revises:
"""

from collections.abc import Sequence

from alembic import op
import sqlalchemy as sa


revision: str = "0001_runtime_schema"
down_revision: str | None = None
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.create_table(
        "documents",
        sa.Column("id", sa.String(length=36), nullable=False),
        sa.Column("original_filename", sa.String(length=255), nullable=False),
        sa.Column("stored_path", sa.Text(), nullable=False),
        sa.Column("media_type", sa.String(length=127), nullable=False),
        sa.Column("size_bytes", sa.BigInteger(), nullable=False),
        sa.Column("sha256", sa.String(length=64), nullable=False),
        sa.Column("status", sa.String(length=32), nullable=False),
        sa.Column("extracted_text", sa.Text(), nullable=True),
        sa.Column("error_message", sa.Text(), nullable=True),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("CURRENT_TIMESTAMP"),
            nullable=False,
        ),
        sa.Column(
            "updated_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("CURRENT_TIMESTAMP"),
            nullable=False,
        ),
        sa.CheckConstraint(
            "status IN ('uploaded', 'parsing', 'chunking', 'embedding', "
            "'indexing', 'ready', 'failed', 'deleting', 'deleted')",
            name=op.f("ck_documents_status"),
        ),
        sa.CheckConstraint(
            "size_bytes >= 0",
            name=op.f("ck_documents_size_bytes_nonnegative"),
        ),
        sa.CheckConstraint(
            "length(sha256) = 64",
            name=op.f("ck_documents_sha256_length"),
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_documents")),
        sa.UniqueConstraint("stored_path", name=op.f("uq_documents_stored_path")),
    )
    op.create_index("ix_documents_sha256", "documents", ["sha256"], unique=False)
    op.create_index("ix_documents_status", "documents", ["status"], unique=False)

    op.create_table(
        "document_chunks",
        sa.Column("id", sa.String(length=64), nullable=False),
        sa.Column("document_id", sa.String(length=36), nullable=False),
        sa.Column("chunk_index", sa.Integer(), nullable=False),
        sa.Column("text", sa.Text(), nullable=False),
        sa.Column("start_char", sa.Integer(), nullable=False),
        sa.Column("end_char", sa.Integer(), nullable=False),
        sa.Column("source_file", sa.Text(), nullable=False),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("CURRENT_TIMESTAMP"),
            nullable=False,
        ),
        sa.CheckConstraint(
            "chunk_index >= 0",
            name=op.f("ck_document_chunks_chunk_index_nonnegative"),
        ),
        sa.CheckConstraint(
            "start_char >= 0",
            name=op.f("ck_document_chunks_start_char_nonnegative"),
        ),
        sa.CheckConstraint(
            "end_char > start_char",
            name=op.f("ck_document_chunks_valid_char_range"),
        ),
        sa.CheckConstraint(
            "length(text) > 0",
            name=op.f("ck_document_chunks_text_nonempty"),
        ),
        sa.ForeignKeyConstraint(
            ["document_id"],
            ["documents.id"],
            name=op.f("fk_document_chunks_document_id_documents"),
            ondelete="CASCADE",
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_document_chunks")),
        sa.UniqueConstraint(
            "document_id",
            "chunk_index",
            name=op.f("uq_document_chunks_document_chunk_index"),
        ),
    )
    op.create_index(
        "ix_document_chunks_document_id",
        "document_chunks",
        ["document_id"],
        unique=False,
    )

    op.create_table(
        "ingestion_jobs",
        sa.Column("id", sa.String(length=36), nullable=False),
        sa.Column("document_id", sa.String(length=36), nullable=False),
        sa.Column("status", sa.String(length=32), nullable=False),
        sa.Column("stage", sa.String(length=32), nullable=False),
        sa.Column("attempt_count", sa.Integer(), nullable=False),
        sa.Column("error_message", sa.Text(), nullable=True),
        sa.Column("started_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("finished_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("CURRENT_TIMESTAMP"),
            nullable=False,
        ),
        sa.Column(
            "updated_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("CURRENT_TIMESTAMP"),
            nullable=False,
        ),
        sa.CheckConstraint(
            "status IN ('queued', 'running', 'succeeded', 'failed', 'cancelled')",
            name=op.f("ck_ingestion_jobs_status"),
        ),
        sa.CheckConstraint(
            "stage IN ('uploaded', 'parsing', 'chunking', 'embedding', "
            "'indexing', 'complete')",
            name=op.f("ck_ingestion_jobs_stage"),
        ),
        sa.CheckConstraint(
            "attempt_count >= 0",
            name=op.f("ck_ingestion_jobs_attempt_count_nonnegative"),
        ),
        sa.CheckConstraint(
            "finished_at IS NULL OR started_at IS NULL OR finished_at >= started_at",
            name=op.f("ck_ingestion_jobs_valid_execution_times"),
        ),
        sa.ForeignKeyConstraint(
            ["document_id"],
            ["documents.id"],
            name=op.f("fk_ingestion_jobs_document_id_documents"),
            ondelete="CASCADE",
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_ingestion_jobs")),
    )
    op.create_index(
        "ix_ingestion_jobs_document_id",
        "ingestion_jobs",
        ["document_id"],
        unique=False,
    )
    op.create_index("ix_ingestion_jobs_status", "ingestion_jobs", ["status"], unique=False)

    op.create_table(
        "index_snapshots",
        sa.Column("id", sa.String(length=36), nullable=False),
        sa.Column("version", sa.Integer(), nullable=False),
        sa.Column("status", sa.String(length=32), nullable=False),
        sa.Column("document_count", sa.Integer(), nullable=False),
        sa.Column("chunk_count", sa.Integer(), nullable=False),
        sa.Column("dense_index_path", sa.Text(), nullable=True),
        sa.Column("dense_index_sha256", sa.String(length=64), nullable=True),
        sa.Column("dense_mapping_path", sa.Text(), nullable=True),
        sa.Column("dense_mapping_sha256", sa.String(length=64), nullable=True),
        sa.Column("sparse_index_path", sa.Text(), nullable=True),
        sa.Column("sparse_index_sha256", sa.String(length=64), nullable=True),
        sa.Column("dense_config_fingerprint", sa.String(length=64), nullable=True),
        sa.Column("sparse_config_fingerprint", sa.String(length=64), nullable=True),
        sa.Column("is_active", sa.Boolean(), nullable=False),
        sa.Column("activated_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("error_message", sa.Text(), nullable=True),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("CURRENT_TIMESTAMP"),
            nullable=False,
        ),
        sa.Column(
            "updated_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("CURRENT_TIMESTAMP"),
            nullable=False,
        ),
        sa.CheckConstraint(
            "status IN ('building', 'ready', 'failed')",
            name=op.f("ck_index_snapshots_status"),
        ),
        sa.CheckConstraint(
            "version > 0",
            name=op.f("ck_index_snapshots_version_positive"),
        ),
        sa.CheckConstraint(
            "document_count >= 0",
            name=op.f("ck_index_snapshots_document_count_nonnegative"),
        ),
        sa.CheckConstraint(
            "chunk_count >= 0",
            name=op.f("ck_index_snapshots_chunk_count_nonnegative"),
        ),
        sa.CheckConstraint(
            "is_active IN (0, 1)",
            name=op.f("ck_index_snapshots_is_active_boolean"),
        ),
        sa.CheckConstraint(
            "dense_index_sha256 IS NULL OR length(dense_index_sha256) = 64",
            name=op.f("ck_index_snapshots_dense_index_sha256_length"),
        ),
        sa.CheckConstraint(
            "dense_mapping_sha256 IS NULL OR length(dense_mapping_sha256) = 64",
            name=op.f("ck_index_snapshots_dense_mapping_sha256_length"),
        ),
        sa.CheckConstraint(
            "sparse_index_sha256 IS NULL OR length(sparse_index_sha256) = 64",
            name=op.f("ck_index_snapshots_sparse_index_sha256_length"),
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_index_snapshots")),
        sa.UniqueConstraint("version", name=op.f("uq_index_snapshots_version")),
    )
    op.create_index(
        "ix_index_snapshots_status",
        "index_snapshots",
        ["status"],
        unique=False,
    )
    op.create_index(
        "uq_index_snapshots_single_active",
        "index_snapshots",
        ["is_active"],
        unique=True,
        sqlite_where=sa.text("is_active = 1"),
    )


def downgrade() -> None:
    op.drop_index("uq_index_snapshots_single_active", table_name="index_snapshots")
    op.drop_index("ix_index_snapshots_status", table_name="index_snapshots")
    op.drop_table("index_snapshots")

    op.drop_index("ix_ingestion_jobs_status", table_name="ingestion_jobs")
    op.drop_index("ix_ingestion_jobs_document_id", table_name="ingestion_jobs")
    op.drop_table("ingestion_jobs")

    op.drop_index("ix_document_chunks_document_id", table_name="document_chunks")
    op.drop_table("document_chunks")

    op.drop_index("ix_documents_status", table_name="documents")
    op.drop_index("ix_documents_sha256", table_name="documents")
    op.drop_table("documents")
