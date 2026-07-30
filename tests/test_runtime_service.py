from __future__ import annotations

from pathlib import Path
import asyncio

import numpy as np
import pytest
from sqlalchemy import select
from sqlalchemy.orm import Session, sessionmaker

from enterprise_rag.db import Base, Document, DocumentChunk, IndexSnapshot, IngestionJob
from enterprise_rag.db.session import create_database_engine, create_session_factory
from enterprise_rag.ingestion.service import IngestionService
from enterprise_rag.ingestion.jobs import IngestionWorker
from enterprise_rag.runtime.snapshot import (
    EmptyCorpusError,
    SnapshotError,
    SnapshotManager,
)
from enterprise_rag.service.config import (
    DatabaseSettings,
    RuntimeSettings,
    ServiceSettings,
    StorageSettings,
)
from enterprise_rag.service.search import SearchService


PROJECT_ROOT = Path(__file__).resolve().parents[1]


class FakeEncoder:
    dimension = 4
    max_seq_length = 512

    def __init__(self) -> None:
        self.fail = False

    def _encode(self, texts: list[str]) -> np.ndarray:
        if self.fail:
            raise RuntimeError("injected encoder failure")
        rows = []
        for text in texts:
            values = np.array(
                [
                    1.0 + text.lower().count("reset"),
                    1.0 + text.lower().count("network"),
                    1.0 + text.lower().count("power"),
                    1.0 + len(text) % 7,
                ],
                dtype=np.float32,
            )
            rows.append(values / np.linalg.norm(values))
        return np.stack(rows).astype(np.float32)

    def encode_passages(self, texts):
        return self._encode(list(texts))

    def encode_questions(self, texts):
        return self._encode(list(texts))

    def token_lengths(self, texts, *, is_query):
        return [len(text.split()) for text in texts]


class FakePairScorer:
    model_parameter_count = 1
    environment = {}

    def tokenization_diagnostics(self, queries, passages):
        return {"input_truncated": [len(text) for text in passages]}

    def score_pairs(self, queries, passages):
        return np.array(
            [float("reset" in passage.lower()) for passage in passages],
            dtype=np.float32,
        )


def _database(tmp_path: Path) -> tuple[sessionmaker[Session], object]:
    database = DatabaseSettings(
        url=f"sqlite:///{tmp_path / 'runtime.db'}",
        echo=False,
        busy_timeout_ms=5000,
        foreign_keys=True,
        wal=True,
    )
    engine = create_database_engine(database)
    Base.metadata.create_all(engine)
    return create_session_factory(engine), engine


def _runtime_settings(tmp_path: Path) -> RuntimeSettings:
    return RuntimeSettings(
        index_directory=tmp_path / "indexes",
        dense_config=PROJECT_ROOT / "configs/dense.toml",
        sparse_config=PROJECT_ROOT / "configs/sparse_hybrid.toml",
        reranker_config=PROJECT_ROOT / "configs/reranker.toml",
        generation_config=PROJECT_ROOT / "configs/generation.toml",
        retrieval_config=PROJECT_ROOT / "configs/retrieval.toml",
    )


def _add_document(
    factory: sessionmaker[Session],
    *,
    document_id: str,
    status: str,
    text: str,
) -> None:
    with factory.begin() as session:
        session.add(
            Document(
                id=document_id,
                original_filename=f"{document_id}.txt",
                stored_path=f"uploads/{document_id}.txt",
                media_type="text/plain",
                size_bytes=len(text),
                sha256=(document_id[0] if document_id else "a") * 64,
                status=status,
                extracted_text=text,
            )
        )
        session.add(
            DocumentChunk(
                id=f"chunk-{document_id}",
                document_id=document_id,
                chunk_index=0,
                text=text,
                start_char=0,
                end_char=len(text),
                source_file=f"{document_id}.txt",
            )
        )


def test_candidate_document_enters_verified_snapshot_and_search_contracts(
    tmp_path: Path,
) -> None:
    factory, engine = _database(tmp_path)
    _add_document(factory, document_id="a-ready", status="ready", text="network guide")
    _add_document(
        factory,
        document_id="b-candidate",
        status="indexing",
        text="reset controller procedure",
    )
    encoder = FakeEncoder()
    manager = SnapshotManager(
        session_factory=factory,
        settings=_runtime_settings(tmp_path),
        encoder_factory=lambda: encoder,
    )
    snapshot = manager.rebuild(candidate_document_ids={"b-candidate"})
    assert [row["document_id"] for row in snapshot.chunks] == [
        "a-ready",
        "b-candidate",
    ]
    assert snapshot.dense_index.ntotal == 2
    assert int(snapshot.sparse_index.scores["num_docs"]) == 2
    assert manager.active(refresh=True).snapshot_id == snapshot.snapshot_id

    search = SearchService(manager, reranker_factory=FakePairScorer)
    for method in ("dense", "bm25", "hybrid", "reranker"):
        results = search.search("reset controller", method=method, top_k=2)
        assert len(results) == 2
        assert set(results[0]) == {
            "document_id",
            "chunk_id",
            "chunk_index",
            "original_filename",
            "source_file",
            "text",
            "start_char",
            "end_char",
            "score",
            "rank",
        }
        assert [row["rank"] for row in results] == [1, 2]
    engine.dispose()


def test_failed_rebuild_keeps_previous_active_snapshot(tmp_path: Path) -> None:
    factory, engine = _database(tmp_path)
    _add_document(factory, document_id="a-ready", status="ready", text="network guide")
    encoder = FakeEncoder()
    manager = SnapshotManager(
        session_factory=factory,
        settings=_runtime_settings(tmp_path),
        encoder_factory=lambda: encoder,
    )
    first = manager.rebuild()
    encoder.fail = True
    with pytest.raises(RuntimeError, match="injected"):
        manager.rebuild()
    active = manager.active(refresh=True)
    assert active.snapshot_id == first.snapshot_id
    with factory() as session:
        failed = session.scalar(
            select(IndexSnapshot).where(IndexSnapshot.status == "failed")
        )
        assert failed is not None
        assert failed.is_active is False
    engine.dispose()


def test_empty_snapshot_after_last_document_deletion_and_corruption_detection(
    tmp_path: Path,
) -> None:
    factory, engine = _database(tmp_path)
    _add_document(factory, document_id="a-ready", status="ready", text="power guide")
    manager = SnapshotManager(
        session_factory=factory,
        settings=_runtime_settings(tmp_path),
        encoder_factory=FakeEncoder,
    )
    nonempty = manager.rebuild()
    (nonempty.directory / "dense.faiss").write_bytes(b"corrupt")
    with pytest.raises(SnapshotError, match="SHA-256"):
        manager.active(refresh=True)

    with factory.begin() as session:
        session.get(Document, "a-ready").status = "deleting"
    empty = manager.rebuild()
    assert empty.empty
    with pytest.raises(EmptyCorpusError):
        SearchService(manager).search("anything", method="dense", top_k=1)
    engine.dispose()


def test_interrupted_build_is_failed_and_config_mismatch_is_rejected(
    tmp_path: Path,
) -> None:
    factory, engine = _database(tmp_path)
    _add_document(factory, document_id="a-ready", status="ready", text="network guide")
    manager = SnapshotManager(
        session_factory=factory,
        settings=_runtime_settings(tmp_path),
        encoder_factory=FakeEncoder,
    )
    snapshot = manager.rebuild()
    with factory.begin() as session:
        session.add(
            IndexSnapshot(
                id="interrupted",
                version=2,
                status="building",
                document_count=0,
                chunk_count=0,
                is_active=False,
            )
        )
    assert manager.recover_interrupted_builds() == 1
    with factory() as session:
        interrupted = session.get(IndexSnapshot, "interrupted")
        assert interrupted.status == "failed"
        assert interrupted.is_active is False

    manifest_path = snapshot.directory / "manifest.json"
    manifest = __import__("json").loads(manifest_path.read_text())
    manifest["dense_config_fingerprint"] = "0" * 64
    manifest_path.write_text(
        __import__("json").dumps(
            manifest, sort_keys=True, separators=(",", ":")
        )
        + "\n",
        encoding="utf-8",
    )
    with pytest.raises(SnapshotError, match="configuration fingerprint"):
        manager.active(refresh=True)
    engine.dispose()


class RecordingSnapshotManager:
    def __init__(self) -> None:
        self.calls: list[set[str]] = []
        self.fail = False

    def rebuild(self, *, candidate_document_ids=None):
        self.calls.append(set(candidate_document_ids or set()))
        if self.fail:
            raise SnapshotError("injected snapshot failure")
        return object()

    def recover_interrupted_builds(self):
        return 0


def _service_settings(tmp_path: Path) -> ServiceSettings:
    return ServiceSettings(
        host="127.0.0.1",
        port=8000,
        database=DatabaseSettings(
            url=f"sqlite:///{tmp_path / 'service.db'}",
            echo=False,
            busy_timeout_ms=5000,
            foreign_keys=True,
            wal=True,
        ),
        storage=StorageSettings(tmp_path / "uploads", 1024, 8),
        runtime=_runtime_settings(tmp_path),
        queue_size=10,
    )


def test_ingestion_retry_is_idempotent_and_delete_failure_restores_ready(
    tmp_path: Path,
) -> None:
    factory, engine = _database(tmp_path)
    source = tmp_path / "manual.txt"
    source.write_text("Reset procedure.\n\nThen verify power.", encoding="utf-8")
    with factory.begin() as session:
        session.add(
            Document(
                id="doc",
                original_filename="manual.txt",
                stored_path=str(source),
                media_type="text/plain",
                size_bytes=source.stat().st_size,
                sha256="a" * 64,
                status="failed",
            )
        )
        session.add(
            DocumentChunk(
                id="old",
                document_id="doc",
                chunk_index=0,
                text="old",
                start_char=0,
                end_char=3,
                source_file="manual.txt",
            )
        )
    snapshots = RecordingSnapshotManager()
    service = IngestionService(
        settings=_service_settings(tmp_path),
        session_factory=factory,
        snapshot_manager=snapshots,
    )
    job_id = service.retry("doc")
    service.process_job(job_id)
    with factory() as session:
        document = session.get(Document, "doc")
        chunks = list(
            session.scalars(
                select(DocumentChunk).where(DocumentChunk.document_id == "doc")
            )
        )
        assert document.status == "ready"
        assert all(
            chunk.text
            == document.extracted_text[chunk.start_char : chunk.end_char]
            for chunk in chunks
        )
        assert [chunk.chunk_index for chunk in chunks] == list(range(len(chunks)))
    assert snapshots.calls == [{"doc"}]

    delete_job = service.request_delete("doc")
    snapshots.fail = True
    with pytest.raises(SnapshotError):
        service.process_job(delete_job)
    with factory() as session:
        assert session.get(Document, "doc").status == "ready"
        assert session.get(IngestionJob, delete_job).status == "failed"
    engine.dispose()


def test_worker_recovers_running_jobs_in_stable_order(tmp_path: Path) -> None:
    factory, engine = _database(tmp_path)
    with factory.begin() as session:
        session.add(
            Document(
                id="doc",
                original_filename="manual.txt",
                stored_path="uploads/manual.txt",
                media_type="text/plain",
                size_bytes=1,
                sha256="a" * 64,
                status="parsing",
            )
        )
        session.add(
            IngestionJob(
                id="job",
                document_id="doc",
                status="running",
                stage="parsing",
                attempt_count=1,
            )
        )

    class DummyService:
        processed = []

        def process_job(self, job_id):
            self.processed.append(job_id)

    dummy = DummyService()
    worker = IngestionWorker(
        service=dummy,
        snapshot_manager=RecordingSnapshotManager(),
        session_factory=factory,
        queue_size=10,
    )

    async def exercise() -> None:
        await worker.start()
        await worker.queue.join()
        await worker.stop()

    asyncio.run(exercise())
    assert dummy.processed == ["job"]
    with factory() as session:
        job = session.get(IngestionJob, "job")
        assert job.status == "queued"
        assert job.error_message == "recovered after interrupted worker"
    engine.dispose()
