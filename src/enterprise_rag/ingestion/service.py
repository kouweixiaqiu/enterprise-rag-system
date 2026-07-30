from __future__ import annotations

import uuid
from contextlib import suppress
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from sqlalchemy import delete, select
from sqlalchemy.orm import Session, sessionmaker

from enterprise_rag.db.models import Document, DocumentChunk, IngestionJob
from enterprise_rag.ingestion.parsers import DocumentParseError, parse_document
from enterprise_rag.ingestion.storage import AsyncUpload, store_upload
from enterprise_rag.retrieval.chunking import ChunkingError, chunk_document
from enterprise_rag.retrieval.config import load_retrieval_config
from enterprise_rag.runtime.snapshot import SnapshotError, SnapshotManager
from enterprise_rag.service.config import ServiceSettings


class DocumentNotFoundError(LookupError):
    pass


class DocumentStateError(RuntimeError):
    pass


class IngestionService:
    def __init__(
        self,
        *,
        settings: ServiceSettings,
        session_factory: sessionmaker[Session],
        snapshot_manager: SnapshotManager,
    ) -> None:
        self.settings = settings
        self.session_factory = session_factory
        self.snapshot_manager = snapshot_manager
        self.chunking_config = load_retrieval_config(
            settings.runtime.retrieval_config
        ).chunking

    async def create_document(self, upload: AsyncUpload) -> tuple[str, str]:
        stored = await store_upload(
            upload,
            upload_directory=self.settings.storage.upload_directory,
            max_bytes=self.settings.storage.max_upload_bytes,
            chunk_bytes=self.settings.storage.read_chunk_bytes,
        )
        document_id, job_id = str(uuid.uuid4()), str(uuid.uuid4())
        try:
            with self.session_factory.begin() as session:
                session.add(
                    Document(
                        id=document_id,
                        original_filename=stored.original_filename,
                        stored_path=str(stored.stored_path),
                        media_type=stored.media_type,
                        size_bytes=stored.size_bytes,
                        sha256=stored.sha256,
                        status="uploaded",
                    )
                )
                session.add(
                    IngestionJob(
                        id=job_id,
                        document_id=document_id,
                        status="queued",
                        stage="uploaded",
                        attempt_count=0,
                    )
                )
        except Exception:
            stored.stored_path.unlink(missing_ok=True)
            raise
        return document_id, job_id

    def retry(self, document_id: str) -> str:
        job_id = str(uuid.uuid4())
        with self.session_factory.begin() as session:
            document = session.get(Document, document_id)
            if document is None:
                raise DocumentNotFoundError("document not found")
            if document.status != "failed":
                raise DocumentStateError("only failed documents can be retried")
            session.execute(
                delete(DocumentChunk).where(DocumentChunk.document_id == document_id)
            )
            document.status = "uploaded"
            document.extracted_text = None
            document.error_message = None
            session.add(
                IngestionJob(
                    id=job_id,
                    document_id=document_id,
                    status="queued",
                    stage="uploaded",
                    attempt_count=0,
                )
            )
        return job_id

    def request_delete(self, document_id: str) -> str:
        job_id = str(uuid.uuid4())
        with self.session_factory.begin() as session:
            document = session.get(Document, document_id)
            if document is None:
                raise DocumentNotFoundError("document not found")
            if document.status != "ready":
                raise DocumentStateError("only ready documents can be deleted")
            document.status = "deleting"
            document.error_message = None
            session.add(
                IngestionJob(
                    id=job_id,
                    document_id=document_id,
                    status="queued",
                    stage="indexing",
                    attempt_count=0,
                )
            )
        return job_id

    def process_job(self, job_id: str) -> None:
        with self.session_factory.begin() as session:
            job = session.get(IngestionJob, job_id)
            if job is None or job.status in {"succeeded", "failed", "cancelled"}:
                return
            document = session.get(Document, job.document_id)
            if document is None:
                job.status = "failed"
                job.error_message = "document no longer exists"
                return
            deleting = document.status == "deleting"
            job.status = "running"
            job.attempt_count += 1
            job.error_message = None
            job.started_at = datetime.now(timezone.utc)
            job.finished_at = None
            document_id = document.id
            stored_path = Path(document.stored_path)
            original_filename = document.original_filename
        try:
            if deleting:
                self._process_delete(job_id, document_id, stored_path)
            else:
                self._process_ingest(
                    job_id, document_id, stored_path, original_filename
                )
        except Exception as exc:
            if isinstance(exc, (DocumentParseError, ChunkingError, SnapshotError)):
                safe_error = f"{type(exc).__name__}: {exc}"[:1000]
            else:
                safe_error = f"{type(exc).__name__}: processing failed"
            with self.session_factory.begin() as session:
                job = session.get(IngestionJob, job_id)
                document = session.get(Document, document_id)
                if job is not None:
                    job.status = "failed"
                    job.error_message = safe_error
                    job.finished_at = datetime.now(timezone.utc)
                if document is not None:
                    if deleting:
                        document.status = "ready"
                        document.error_message = (
                            "deletion failed; previous index remains active"
                        )
                    else:
                        document.status = "failed"
                        document.error_message = safe_error
            raise

    def _set_stage(
        self,
        document_id: str,
        job_id: str,
        *,
        document_status: str,
        job_stage: str,
    ) -> None:
        with self.session_factory.begin() as session:
            document = session.get(Document, document_id)
            job = session.get(IngestionJob, job_id)
            if document is None or job is None:
                raise DocumentStateError("document or ingestion job disappeared")
            document.status = document_status
            job.stage = job_stage

    def _process_ingest(
        self,
        job_id: str,
        document_id: str,
        stored_path: Path,
        original_filename: str,
    ) -> None:
        self._set_stage(
            document_id, job_id, document_status="parsing", job_stage="parsing"
        )
        text = parse_document(stored_path, original_filename)
        self._set_stage(
            document_id, job_id, document_status="chunking", job_stage="chunking"
        )
        chunks = chunk_document(
            document_id=document_id,
            text=text,
            source_file=original_filename,
            config=self.chunking_config,
        )
        with self.session_factory.begin() as session:
            document = session.get(Document, document_id)
            if document is None:
                raise DocumentStateError("document disappeared during chunking")
            session.execute(
                delete(DocumentChunk).where(DocumentChunk.document_id == document_id)
            )
            document.extracted_text = text
            document.status = "embedding"
            job = session.get(IngestionJob, job_id)
            if job is None:
                raise DocumentStateError("ingestion job disappeared")
            job.stage = "embedding"
            session.add_all(
                [
                    DocumentChunk(
                        id=chunk.chunk_id,
                        document_id=document_id,
                        chunk_index=chunk.chunk_index,
                        text=chunk.text,
                        start_char=chunk.start_char,
                        end_char=chunk.end_char,
                        source_file=chunk.source_file,
                    )
                    for chunk in chunks
                ]
            )
        self._set_stage(
            document_id, job_id, document_status="indexing", job_stage="indexing"
        )
        self.snapshot_manager.rebuild(candidate_document_ids={document_id})
        with self.session_factory.begin() as session:
            document = session.get(Document, document_id)
            job = session.get(IngestionJob, job_id)
            if document is None or job is None:
                raise DocumentStateError("document or job disappeared after indexing")
            document.status = "ready"
            document.error_message = None
            job.status = "succeeded"
            job.stage = "complete"
            job.error_message = None
            job.finished_at = datetime.now(timezone.utc)

    def _process_delete(
        self,
        job_id: str,
        document_id: str,
        stored_path: Path,
    ) -> None:
        self._set_stage(
            document_id,
            job_id,
            document_status="indexing",
            job_stage="indexing",
        )
        self.snapshot_manager.rebuild()
        with self.session_factory.begin() as session:
            document = session.get(Document, document_id)
            job = session.get(IngestionJob, job_id)
            if document is None or job is None:
                raise DocumentStateError("document or job disappeared after deletion")
            session.execute(
                delete(DocumentChunk).where(DocumentChunk.document_id == document_id)
            )
            document.status = "deleted"
            document.extracted_text = None
            document.error_message = None
            job.status = "succeeded"
            job.stage = "complete"
            job.error_message = None
            job.finished_at = datetime.now(timezone.utc)
        with suppress(OSError):
            stored_path.unlink(missing_ok=True)

    def list_documents(self) -> list[Document]:
        with self.session_factory() as session:
            return list(
                session.scalars(
                    select(Document)
                    .where(Document.status != "deleted")
                    .order_by(Document.created_at.desc(), Document.id)
                )
            )

    def get_document(self, document_id: str) -> Document:
        with self.session_factory() as session:
            document = session.get(Document, document_id)
            if document is None or document.status == "deleted":
                raise DocumentNotFoundError("document not found")
            session.expunge(document)
            return document

    def get_job(self, job_id: str) -> IngestionJob:
        with self.session_factory() as session:
            job = session.get(IngestionJob, job_id)
            if job is None:
                raise DocumentNotFoundError("ingestion job not found")
            session.expunge(job)
            return job
