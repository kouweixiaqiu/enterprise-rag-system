from __future__ import annotations

from collections import Counter
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import uvicorn
from fastapi import FastAPI, File, Request, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from sqlalchemy import func, select

from enterprise_rag.api.dependencies import Components, database_revision
from enterprise_rag.api.schemas import (
    AcceptedJobResponse,
    DocumentResponse,
    HealthResponse,
    JobResponse,
    QueryRequest,
    QueryResponse,
    SearchRequest,
    SearchResponse,
    SystemStatusResponse,
)
from enterprise_rag.db.models import Document, IndexSnapshot, IngestionJob
from enterprise_rag.db.session import create_database_engine, create_session_factory
from enterprise_rag.ingestion.jobs import IngestionWorker
from enterprise_rag.ingestion.service import (
    DocumentNotFoundError,
    DocumentStateError,
    IngestionService,
)
from enterprise_rag.ingestion.storage import UploadStorageError
from enterprise_rag.runtime.snapshot import (
    EmptyCorpusError,
    SnapshotError,
    SnapshotManager,
    SnapshotUnavailableError,
)
from enterprise_rag.service.config import ServiceSettings, load_service_settings
from enterprise_rag.service.rag import (
    QueryConfigurationError,
    QueryProviderError,
    QuerySchemaError,
    RagService,
)
from enterprise_rag.service.search import RerankerUnavailableError, SearchService


PACKAGE_ROOT = Path(__file__).resolve().parents[1]
templates = Jinja2Templates(directory=PACKAGE_ROOT / "templates")


def _build_components(settings: ServiceSettings) -> Components:
    engine = create_database_engine(settings.database)
    factory = create_session_factory(engine)
    snapshots = SnapshotManager(
        session_factory=factory,
        settings=settings.runtime,
    )
    ingestion = IngestionService(
        settings=settings,
        session_factory=factory,
        snapshot_manager=snapshots,
    )
    worker = IngestionWorker(
        service=ingestion,
        snapshot_manager=snapshots,
        session_factory=factory,
        queue_size=settings.queue_size,
    )
    search = SearchService(snapshots)
    rag = RagService(search)
    return Components(engine, factory, snapshots, ingestion, worker, search, rag)


def _document_response(document: Document) -> DocumentResponse:
    return DocumentResponse(
        id=document.id,
        original_filename=document.original_filename,
        media_type=document.media_type,
        size_bytes=document.size_bytes,
        sha256=document.sha256,
        status=document.status,
        error_message=document.error_message,
        created_at=document.created_at,
        updated_at=document.updated_at,
    )


def _job_response(job: IngestionJob) -> JobResponse:
    return JobResponse(
        id=job.id,
        document_id=job.document_id,
        status=job.status,
        stage=job.stage,
        attempt_count=job.attempt_count,
        error_message=job.error_message,
        created_at=job.created_at,
        updated_at=job.updated_at,
    )


def create_app(
    *,
    settings: ServiceSettings | None = None,
    components: Components | None = None,
) -> FastAPI:
    resolved_settings = settings or load_service_settings()
    resolved_components = components or _build_components(resolved_settings)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.database_revision = database_revision(
            resolved_components.engine
        )
        if app.state.database_revision == "0001_runtime_schema":
            await resolved_components.worker.start()
        try:
            yield
        finally:
            if resolved_components.worker._task is not None:
                await resolved_components.worker.stop()
            resolved_components.engine.dispose()

    app = FastAPI(
        title="Enterprise RAG System",
        version="0.1.0",
        lifespan=lifespan,
    )
    app.state.settings = resolved_settings
    app.state.components = resolved_components
    static_directory = PACKAGE_ROOT / "static"
    app.mount("/static", StaticFiles(directory=static_directory), name="static")

    def error(status: int, code: str, message: str) -> JSONResponse:
        return JSONResponse(
            status_code=status,
            content={"error": {"code": code, "message": message}},
        )

    @app.middleware("http")
    async def require_migrated_database(request: Request, call_next):
        if (
            request.url.path.startswith("/api/v1/")
            and request.url.path != "/api/v1/system/status"
            and database_revision(resolved_components.engine)
            != "0001_runtime_schema"
        ):
            return error(
                503,
                "database_not_migrated",
                "database migration is required",
            )
        return await call_next(request)

    @app.exception_handler(DocumentNotFoundError)
    async def not_found_handler(_request: Request, exc: DocumentNotFoundError):
        return error(404, "not_found", str(exc))

    @app.exception_handler(RequestValidationError)
    async def request_validation_handler(
        _request: Request, _exc: RequestValidationError
    ):
        return error(422, "request_validation_error", "request validation failed")

    @app.exception_handler(UploadStorageError)
    @app.exception_handler(ValueError)
    async def validation_handler(_request: Request, exc: Exception):
        return error(400, "invalid_request", str(exc))

    @app.exception_handler(DocumentStateError)
    async def state_handler(_request: Request, exc: DocumentStateError):
        return error(409, "invalid_document_state", str(exc))

    @app.exception_handler(EmptyCorpusError)
    async def empty_handler(_request: Request, exc: EmptyCorpusError):
        return error(409, "empty_corpus", str(exc))

    @app.exception_handler(SnapshotUnavailableError)
    async def snapshot_missing_handler(_request: Request, exc: SnapshotUnavailableError):
        with resolved_components.session_factory() as session:
            count = session.scalar(
                select(func.count()).select_from(Document).where(Document.status == "ready")
            )
        if not count:
            return error(409, "empty_corpus", "runtime corpus is empty")
        return error(503, "index_unavailable", str(exc))

    @app.exception_handler(SnapshotError)
    @app.exception_handler(RerankerUnavailableError)
    async def unavailable_handler(_request: Request, exc: Exception):
        return error(503, "service_unavailable", str(exc))

    @app.exception_handler(QueryConfigurationError)
    async def query_config_handler(_request: Request, exc: QueryConfigurationError):
        return error(503, "generation_not_configured", str(exc))

    @app.exception_handler(QueryProviderError)
    @app.exception_handler(QuerySchemaError)
    async def provider_handler(_request: Request, exc: Exception):
        return error(502, "generation_provider_error", str(exc))

    @app.get("/", response_class=HTMLResponse, include_in_schema=False)
    async def page(request: Request):
        return templates.TemplateResponse(
            request=request,
            name="index.html",
            context={
                "max_upload_mb": resolved_settings.storage.max_upload_bytes
                // (1024 * 1024)
            },
        )

    @app.get("/health/live", response_model=HealthResponse)
    async def live() -> HealthResponse:
        return HealthResponse(status="live")

    @app.get("/health/ready", response_model=HealthResponse)
    async def ready() -> HealthResponse | JSONResponse:
        revision = database_revision(resolved_components.engine)
        if revision != "0001_runtime_schema":
            return error(503, "database_not_migrated", "database migration is required")
        with resolved_components.session_factory() as session:
            ready_documents = int(
                session.scalar(
                    select(func.count())
                    .select_from(Document)
                    .where(Document.status == "ready")
                )
                or 0
            )
        if ready_documents == 0:
            return HealthResponse(status="ready", database="ready", corpus="empty")
        try:
            snapshot = resolved_components.snapshot_manager.active(refresh=True)
        except SnapshotError as exc:
            return error(503, "index_unavailable", str(exc))
        return HealthResponse(
            status="ready",
            database="ready",
            corpus="empty" if snapshot.empty else "indexed",
        )

    @app.get("/api/v1/system/status", response_model=SystemStatusResponse)
    async def system_status() -> SystemStatusResponse:
        revision = database_revision(resolved_components.engine)
        if revision != "0001_runtime_schema":
            return SystemStatusResponse(
                database="migration_required",
                corpus="unknown",
                document_counts={},
                job_counts={},
                active_snapshot=None,
            )
        with resolved_components.session_factory() as session:
            document_counts = dict(
                session.execute(
                    select(Document.status, func.count()).group_by(Document.status)
                ).all()
            )
            job_counts = dict(
                session.execute(
                    select(IngestionJob.status, func.count()).group_by(IngestionJob.status)
                ).all()
            )
            active = session.scalar(
                select(IndexSnapshot).where(IndexSnapshot.is_active.is_(True))
            )
        active_payload = (
            {
                "version": active.version,
                "status": active.status,
                "document_count": active.document_count,
                "chunk_count": active.chunk_count,
                "empty": active.chunk_count == 0,
            }
            if active
            else None
        )
        corpus = "empty" if not document_counts.get("ready") else "indexed"
        return SystemStatusResponse(
            database="ready",
            corpus=corpus,
            document_counts=Counter(document_counts),
            job_counts=Counter(job_counts),
            active_snapshot=active_payload,
        )

    @app.post(
        "/api/v1/documents",
        response_model=AcceptedJobResponse,
        status_code=202,
    )
    async def upload_document(file: UploadFile = File(...)) -> AcceptedJobResponse:
        document_id, job_id = await resolved_components.ingestion_service.create_document(
            file
        )
        await resolved_components.worker.enqueue(job_id)
        return AcceptedJobResponse(document_id=document_id, job_id=job_id)

    @app.get("/api/v1/documents", response_model=list[DocumentResponse])
    async def list_documents() -> list[DocumentResponse]:
        return [
            _document_response(document)
            for document in resolved_components.ingestion_service.list_documents()
        ]

    @app.get("/api/v1/documents/{document_id}", response_model=DocumentResponse)
    async def get_document(document_id: str) -> DocumentResponse:
        return _document_response(
            resolved_components.ingestion_service.get_document(document_id)
        )

    @app.get("/api/v1/ingestion-jobs/{job_id}", response_model=JobResponse)
    async def get_job(job_id: str) -> JobResponse:
        return _job_response(resolved_components.ingestion_service.get_job(job_id))

    @app.post(
        "/api/v1/documents/{document_id}/retry",
        response_model=AcceptedJobResponse,
        status_code=202,
    )
    async def retry_document(document_id: str) -> AcceptedJobResponse:
        job_id = resolved_components.ingestion_service.retry(document_id)
        await resolved_components.worker.enqueue(job_id)
        return AcceptedJobResponse(document_id=document_id, job_id=job_id)

    @app.delete(
        "/api/v1/documents/{document_id}",
        response_model=AcceptedJobResponse,
        status_code=202,
    )
    async def delete_document(document_id: str) -> AcceptedJobResponse:
        job_id = resolved_components.ingestion_service.request_delete(document_id)
        await resolved_components.worker.enqueue(job_id)
        return AcceptedJobResponse(document_id=document_id, job_id=job_id)

    @app.post("/api/v1/search", response_model=SearchResponse)
    async def search(payload: SearchRequest) -> SearchResponse:
        results = resolved_components.search_service.search(
            payload.question,
            method=payload.method,
            top_k=payload.top_k,
        )
        return SearchResponse(method=payload.method, results=results)

    @app.post("/api/v1/query", response_model=QueryResponse)
    async def query(payload: QueryRequest) -> QueryResponse:
        return QueryResponse(
            **resolved_components.rag_service.query(payload.question)
        )

    return app


app = create_app()


def run() -> None:
    settings = load_service_settings()
    uvicorn.run(
        "enterprise_rag.api.main:app",
        host=settings.host,
        port=settings.port,
        workers=1,
    )
