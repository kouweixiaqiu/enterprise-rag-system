from __future__ import annotations

import fcntl
import hashlib
import json
import os
import shutil
import uuid
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable, Iterator, Sequence

import numpy as np
from sqlalchemy import func, or_, select, update
from sqlalchemy.orm import Session, sessionmaker

from enterprise_rag.db.models import Document, DocumentChunk, IndexSnapshot
from enterprise_rag.dense.config import DenseConfig, load_dense_config
from enterprise_rag.dense.encoder import Encoder, SentenceTransformerEncoder, validate_embeddings
from enterprise_rag.dense.retrieval import (
    build_index,
    load_index,
    row_mapping,
    save_index,
    validate_row_mapping,
)
from enterprise_rag.service.config import RuntimeSettings
from enterprise_rag.retrieval.config import load_retrieval_config
from enterprise_rag.sparse.config import SparseHybridConfig, load_sparse_hybrid_config
from enterprise_rag.sparse.retrieval import (
    build_bm25_index,
    load_bm25_index,
    save_bm25_index,
    sparse_row_mapping,
    validate_dense_sparse_alignment,
    validate_sparse_row_mapping,
)
from enterprise_rag.sparse.tokenizer import SparseTokenizer


class SnapshotError(RuntimeError):
    pass


class EmptyCorpusError(SnapshotError):
    pass


class SnapshotUnavailableError(SnapshotError):
    pass


@dataclass
class RuntimeSnapshot:
    snapshot_id: str
    version: int
    chunks: list[dict[str, Any]]
    dense_index: Any | None
    dense_mapping: list[dict[str, Any]]
    sparse_index: Any | None
    sparse_mapping: list[dict[str, Any]]
    tokenizer: SparseTokenizer
    directory: Path

    @property
    def empty(self) -> bool:
        return not self.chunks


def _canonical_bytes(value: Any) -> bytes:
    return json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")


def _fingerprint(value: Any) -> str:
    return hashlib.sha256(_canonical_bytes(value)).hexdigest()


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _write_json(path: Path, value: Any) -> None:
    path.write_bytes(_canonical_bytes(value) + b"\n")


def _write_jsonl(path: Path, rows: Sequence[dict[str, Any]]) -> None:
    with path.open("wb") as stream:
        for row in rows:
            stream.write(_canonical_bytes(row) + b"\n")


def _read_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise SnapshotError(f"invalid JSON object: {path.name}")
    return value


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open("r", encoding="utf-8") as stream:
        for line in stream:
            if not line.strip():
                raise SnapshotError(f"blank JSONL line: {path.name}")
            value = json.loads(line)
            if not isinstance(value, dict):
                raise SnapshotError(f"invalid JSONL object: {path.name}")
            rows.append(value)
    return rows


def _runtime_fingerprints(
    dense: DenseConfig, sparse: SparseHybridConfig
) -> tuple[str, str]:
    dense_payload = {
        "model": asdict(dense.model),
        "index": asdict(dense.index),
    }
    sparse_payload = {
        "bm25": asdict(sparse.bm25),
        "tokenizer": asdict(sparse.tokenizer),
        "hybrid": asdict(sparse.hybrid),
    }
    return _fingerprint(dense_payload), _fingerprint(sparse_payload)


@contextmanager
def _exclusive_lock(path: Path) -> Iterator[None]:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+b") as stream:
        fcntl.flock(stream.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(stream.fileno(), fcntl.LOCK_UN)


class SnapshotManager:
    def __init__(
        self,
        *,
        session_factory: sessionmaker[Session],
        settings: RuntimeSettings,
        encoder_factory: Callable[[], Encoder] | None = None,
    ) -> None:
        self.session_factory = session_factory
        self.settings = settings
        self.dense_config = load_dense_config(settings.dense_config)
        self.sparse_config = load_sparse_hybrid_config(settings.sparse_config)
        self.retrieval_config = load_retrieval_config(settings.retrieval_config)
        self.tokenizer = SparseTokenizer(self.sparse_config.tokenizer)
        self._encoder_factory = encoder_factory or self._default_encoder
        self._encoder: Encoder | None = None
        self._cached: RuntimeSnapshot | None = None

    def _default_encoder(self) -> Encoder:
        return SentenceTransformerEncoder(
            self.dense_config.model,
            self.dense_config.outputs.model_cache,
        )

    @property
    def encoder(self) -> Encoder:
        if self._encoder is None:
            self._encoder = self._encoder_factory()
        return self._encoder

    def recover_interrupted_builds(self) -> int:
        with self.session_factory.begin() as session:
            rows = session.scalars(
                select(IndexSnapshot).where(IndexSnapshot.status == "building")
            ).all()
            for row in rows:
                row.status = "failed"
                row.is_active = False
                row.error_message = "index build was interrupted before activation"
            return len(rows)

    def _next_version(self) -> int:
        with self.session_factory() as session:
            return int(session.scalar(select(func.max(IndexSnapshot.version))) or 0) + 1

    def _corpus(self, candidate_document_ids: set[str]) -> list[dict[str, Any]]:
        with self.session_factory() as session:
            rows = session.execute(
                select(DocumentChunk, Document.original_filename)
                .join(Document, Document.id == DocumentChunk.document_id)
                .where(
                    or_(
                        Document.status == "ready",
                        Document.id.in_(candidate_document_ids),
                    ),
                    Document.status.notin_(("deleting", "deleted", "failed")),
                )
                .order_by(Document.id, DocumentChunk.chunk_index)
            ).all()
        return [
            {
                "chunk_id": chunk.id,
                "document_id": chunk.document_id,
                "chunk_index": chunk.chunk_index,
                "text": chunk.text,
                "start_char": chunk.start_char,
                "end_char": chunk.end_char,
                "source_file": chunk.source_file,
                "original_filename": original_filename,
            }
            for chunk, original_filename in rows
        ]

    def rebuild(self, *, candidate_document_ids: set[str] | None = None) -> RuntimeSnapshot:
        candidates = candidate_document_ids or set()
        root = self.settings.index_directory
        root.mkdir(parents=True, exist_ok=True)
        with _exclusive_lock(root / ".rebuild.lock"):
            version = self._next_version()
            snapshot_id = str(uuid.uuid4())
            name = f"snapshot-{version:08d}"
            temporary = root / f".build-{snapshot_id}"
            target = root / name
            dense_fp, sparse_fp = _runtime_fingerprints(
                self.dense_config, self.sparse_config
            )
            with self.session_factory.begin() as session:
                session.add(
                    IndexSnapshot(
                        id=snapshot_id,
                        version=version,
                        status="building",
                        document_count=0,
                        chunk_count=0,
                        dense_index_path=name,
                        dense_config_fingerprint=dense_fp,
                        sparse_config_fingerprint=sparse_fp,
                        is_active=False,
                    )
                )
            try:
                chunks = self._corpus(candidates)
                document_count = len({row["document_id"] for row in chunks})
                temporary.mkdir()
                _write_jsonl(temporary / "chunks.jsonl", chunks)
                dense_mapping = row_mapping(chunks)
                sparse_mapping = sparse_row_mapping(chunks)
                _write_jsonl(temporary / "dense_mapping.jsonl", dense_mapping)
                _write_jsonl(temporary / "sparse_mapping.jsonl", sparse_mapping)
                files = {
                    "chunks.jsonl": _sha256(temporary / "chunks.jsonl"),
                    "dense_mapping.jsonl": _sha256(temporary / "dense_mapping.jsonl"),
                    "sparse_mapping.jsonl": _sha256(temporary / "sparse_mapping.jsonl"),
                }
                dimension = self.dense_config.model.expected_dimension
                if chunks:
                    vectors = validate_embeddings(
                        self.encoder.encode_passages([row["text"] for row in chunks]),
                        count=len(chunks),
                        dimension=self.encoder.dimension,
                    )
                    dimension = self.encoder.dimension
                    dense_index = build_index(vectors)
                    save_index(temporary / "dense.faiss", dense_index)
                    sparse_index, _ = build_bm25_index(
                        self.tokenizer.tokenize_many(
                            [row["text"] for row in chunks]
                        ),
                        self.sparse_config.bm25,
                    )
                    save_bm25_index(sparse_index, temporary / "bm25")
                    files["dense.faiss"] = _sha256(temporary / "dense.faiss")
                    for file_path in sorted((temporary / "bm25").iterdir()):
                        files[f"bm25/{file_path.name}"] = _sha256(file_path)
                manifest = {
                    "schema_version": 1,
                    "snapshot_id": snapshot_id,
                    "version": version,
                    "empty": not chunks,
                    "document_count": document_count,
                    "chunk_count": len(chunks),
                    "embedding_dimension": dimension,
                    "embedding_model": {
                        "model_id": self.dense_config.model.model_id,
                        "model_revision": self.dense_config.model.model_revision,
                    },
                    "chunking_config": self.retrieval_config.chunking.as_dict(),
                    "chunking_config_fingerprint": (
                        self.retrieval_config.chunking.fingerprint()
                    ),
                    "dense_config_fingerprint": dense_fp,
                    "sparse_config_fingerprint": sparse_fp,
                    "files": files,
                }
                _write_json(temporary / "manifest.json", manifest)
                os.replace(temporary, target)
                loaded = self._load_directory(target)
                with self.session_factory.begin() as session:
                    session.execute(
                        update(IndexSnapshot)
                        .where(IndexSnapshot.is_active.is_(True))
                        .values(is_active=False)
                    )
                    row = session.get(IndexSnapshot, snapshot_id)
                    if row is None:
                        raise SnapshotError("building snapshot row disappeared")
                    row.status = "ready"
                    row.is_active = True
                    row.document_count = document_count
                    row.chunk_count = len(chunks)
                    row.dense_index_sha256 = files.get("dense.faiss")
                    row.dense_mapping_path = f"{name}/dense_mapping.jsonl"
                    row.dense_mapping_sha256 = files["dense_mapping.jsonl"]
                    row.sparse_index_path = f"{name}/bm25" if chunks else None
                    row.sparse_index_sha256 = _fingerprint(
                        {key: value for key, value in files.items() if key.startswith("bm25/")}
                    ) if chunks else None
                    row.activated_at = func.current_timestamp()
                self._cached = loaded
                return loaded
            except Exception as exc:
                if temporary.exists():
                    shutil.rmtree(temporary)
                with self.session_factory.begin() as session:
                    row = session.get(IndexSnapshot, snapshot_id)
                    if row is not None and row.status == "building":
                        row.status = "failed"
                        row.error_message = f"{type(exc).__name__}: {exc}"[:1000]
                raise

    def _load_directory(self, directory: Path) -> RuntimeSnapshot:
        manifest = _read_json(directory / "manifest.json")
        if manifest.get("schema_version") != 1:
            raise SnapshotError("unsupported runtime snapshot schema")
        dense_fp, sparse_fp = _runtime_fingerprints(
            self.dense_config, self.sparse_config
        )
        if manifest.get("dense_config_fingerprint") != dense_fp:
            raise SnapshotError("runtime Dense configuration fingerprint mismatch")
        if manifest.get("sparse_config_fingerprint") != sparse_fp:
            raise SnapshotError("runtime sparse configuration fingerprint mismatch")
        if manifest.get(
            "chunking_config_fingerprint"
        ) != self.retrieval_config.chunking.fingerprint():
            raise SnapshotError("runtime chunking configuration fingerprint mismatch")
        for relative, expected in manifest.get("files", {}).items():
            path = directory / relative
            if not path.is_file() or _sha256(path) != expected:
                raise SnapshotError(f"snapshot file failed SHA-256 validation: {relative}")
        chunks = _read_jsonl(directory / "chunks.jsonl")
        dense_mapping = _read_jsonl(directory / "dense_mapping.jsonl")
        sparse_mapping = _read_jsonl(directory / "sparse_mapping.jsonl")
        if len(chunks) != manifest.get("chunk_count"):
            raise SnapshotError("snapshot chunk count mismatch")
        if len({row["document_id"] for row in chunks}) != manifest.get(
            "document_count"
        ):
            raise SnapshotError("snapshot document count mismatch")
        validate_row_mapping(chunks, dense_mapping)
        validate_sparse_row_mapping(chunks, sparse_mapping)
        validate_dense_sparse_alignment(sparse_mapping, dense_mapping)
        dense_index = sparse_index = None
        if chunks:
            dense_index = load_index(directory / "dense.faiss")
            if dense_index.ntotal != len(chunks):
                raise SnapshotError("FAISS count mismatch")
            if dense_index.d != manifest.get("embedding_dimension"):
                raise SnapshotError("FAISS dimension mismatch")
            sparse_index = load_bm25_index(directory / "bm25")
            if int(sparse_index.scores["num_docs"]) != len(chunks):
                raise SnapshotError("BM25 count mismatch")
        return RuntimeSnapshot(
            snapshot_id=str(manifest["snapshot_id"]),
            version=int(manifest["version"]),
            chunks=chunks,
            dense_index=dense_index,
            dense_mapping=dense_mapping,
            sparse_index=sparse_index,
            sparse_mapping=sparse_mapping,
            tokenizer=self.tokenizer,
            directory=directory,
        )

    def active(self, *, refresh: bool = False) -> RuntimeSnapshot:
        with self.session_factory() as session:
            row = session.scalar(
                select(IndexSnapshot).where(
                    IndexSnapshot.is_active.is_(True),
                    IndexSnapshot.status == "ready",
                )
            )
        if row is None:
            raise SnapshotUnavailableError("no active runtime index snapshot")
        if not refresh and self._cached and self._cached.snapshot_id == row.id:
            return self._cached
        directory = self.settings.index_directory / str(row.dense_index_path)
        loaded = self._load_directory(directory)
        if loaded.snapshot_id != row.id:
            raise SnapshotError("active snapshot identity mismatch")
        manifest = _read_json(directory / "manifest.json")
        files = manifest["files"]
        if row.dense_mapping_sha256 != files.get("dense_mapping.jsonl"):
            raise SnapshotError("active Dense mapping database SHA mismatch")
        if row.dense_index_sha256 != files.get("dense.faiss"):
            raise SnapshotError("active FAISS database SHA mismatch")
        sparse_files = {
            key: value for key, value in files.items() if key.startswith("bm25/")
        }
        expected_sparse = _fingerprint(sparse_files) if sparse_files else None
        if row.sparse_index_sha256 != expected_sparse:
            raise SnapshotError("active BM25 database SHA mismatch")
        self._cached = loaded
        return loaded
