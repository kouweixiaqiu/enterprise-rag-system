from __future__ import annotations

import json
import time
from pathlib import Path

from alembic import command
from alembic.config import Config
from fastapi.testclient import TestClient

from enterprise_rag.api.dependencies import Components
from enterprise_rag.api.main import create_app
from enterprise_rag.db.session import create_database_engine, create_session_factory
from enterprise_rag.ingestion.jobs import IngestionWorker
from enterprise_rag.ingestion.service import IngestionService
from enterprise_rag.runtime.snapshot import SnapshotManager
from enterprise_rag.service.rag import RagService
from enterprise_rag.service.rag import QueryConfigurationError
from enterprise_rag.service.search import RerankerUnavailableError, SearchService
from tests.test_runtime_service import FakeEncoder, _service_settings


PROJECT_ROOT = Path(__file__).resolve().parents[1]


class FakeTransport:
    def __init__(self) -> None:
        self.payloads = []

    def create(self, payload):
        self.payloads.append(payload)
        return {
            "content": json.dumps(
                {
                    "answer": "Follow the reset procedure.",
                    "citations": ["S1"],
                    "insufficient_context": False,
                }
            ),
            "prompt_tokens": 20,
            "completion_tokens": 8,
            "total_tokens": 28,
            "cost": 0.0,
        }


def _components(tmp_path: Path, transport: FakeTransport, *, migrate: bool = True):
    settings = _service_settings(tmp_path)
    config = Config(str(PROJECT_ROOT / "alembic.ini"))
    config.set_main_option("script_location", str(PROJECT_ROOT / "alembic"))
    config.set_main_option("sqlalchemy.url", settings.database.url)
    if migrate:
        command.upgrade(config, "head")
    engine = create_database_engine(settings.database)
    factory = create_session_factory(engine)
    snapshots = SnapshotManager(
        session_factory=factory,
        settings=settings.runtime,
        encoder_factory=FakeEncoder,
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
        queue_size=10,
    )
    search = SearchService(snapshots)
    rag = RagService(search, transport_factory=lambda: transport)
    return settings, Components(
        engine, factory, snapshots, ingestion, worker, search, rag
    )


def _wait_for_job(client: TestClient, job_id: str) -> dict:
    deadline = time.monotonic() + 8
    while time.monotonic() < deadline:
        response = client.get(f"/api/v1/ingestion-jobs/{job_id}")
        assert response.status_code == 200
        body = response.json()
        if body["status"] in {"succeeded", "failed"}:
            return body
        time.sleep(0.02)
    raise AssertionError("ingestion job did not finish")


def test_api_page_upload_search_query_delete_and_empty_corpus(tmp_path: Path) -> None:
    transport = FakeTransport()
    settings, components = _components(tmp_path, transport)
    app = create_app(settings=settings, components=components)
    with TestClient(app) as client:
        assert client.get("/health/live").json() == {
            "status": "live",
            "database": None,
            "corpus": None,
        }
        ready = client.get("/health/ready")
        assert ready.status_code == 200
        assert ready.json()["corpus"] == "empty"
        assert "Answers grounded" in client.get("/").text
        assert client.get("/static/app.js").status_code == 200

        upload = client.post(
            "/api/v1/documents",
            files={"file": ("manual.txt", b"Reset the controller. Then verify power.", "text/plain")},
        )
        assert upload.status_code == 202
        accepted = upload.json()
        job = _wait_for_job(client, accepted["job_id"])
        assert job["status"] == "succeeded"
        document = client.get(
            f"/api/v1/documents/{accepted['document_id']}"
        ).json()
        assert document["status"] == "ready"

        for method in ("dense", "bm25", "hybrid"):
            response = client.post(
                "/api/v1/search",
                json={"question": "How do I reset it?", "method": method, "top_k": 5},
            )
            assert response.status_code == 200
            assert response.json()["results"][0]["original_filename"] == "manual.txt"

        generated = client.post(
            "/api/v1/query",
            json={"question": "How do I reset it?"},
        )
        assert generated.status_code == 200
        assert generated.json()["citations"][0]["document_id"] == accepted["document_id"]
        serialized_prompt = json.dumps(transport.payloads[0])
        assert "gold_document_id" not in serialized_prompt
        assert '"score"' not in serialized_prompt
        assert "reference_answer" not in serialized_prompt
        assert transport.payloads[0]["temperature"] == 0.0
        assert transport.payloads[0]["seed"] == 42
        assert transport.payloads[0]["max_tokens"] == 512
        assert transport.payloads[0]["n"] == 1
        assert transport.payloads[0]["stream"] is False

        active = components.snapshot_manager.active()
        dense_path = active.directory / "dense.faiss"
        original_index = dense_path.read_bytes()
        dense_path.write_bytes(b"corrupt")
        damaged_ready = client.get("/health/ready")
        assert damaged_ready.status_code == 503
        assert damaged_ready.json()["error"]["code"] == "index_unavailable"
        dense_path.write_bytes(original_index)

        deletion = client.delete(
            f"/api/v1/documents/{accepted['document_id']}"
        )
        assert deletion.status_code == 202
        assert _wait_for_job(client, deletion.json()["job_id"])["status"] == "succeeded"
        empty_search = client.post(
            "/api/v1/search",
            json={"question": "anything", "method": "dense", "top_k": 1},
        )
        assert empty_search.status_code == 409
        assert empty_search.json()["error"]["code"] == "empty_corpus"
        assert client.get("/health/ready").json()["corpus"] == "empty"


def test_api_rejects_unsupported_upload_and_maps_generation_errors(
    tmp_path: Path,
) -> None:
    transport = FakeTransport()
    settings, components = _components(tmp_path, transport)
    app = create_app(settings=settings, components=components)
    with TestClient(app) as client:
        response = client.post(
            "/api/v1/documents",
            files={"file": ("payload.exe", b"bad", "application/octet-stream")},
        )
        assert response.status_code == 400
        assert "unsupported" in response.json()["error"]["message"]
        invalid = client.post(
            "/api/v1/search",
            json={"question": "", "method": "dense", "top_k": 0},
        )
        assert invalid.status_code == 422
        assert invalid.json()["error"]["code"] == "request_validation_error"
        status = client.get("/api/v1/system/status").json()
        assert "OPENROUTER_API_KEY" not in json.dumps(status)
        assert status["database"] == "ready"


def test_readiness_reports_database_migration_required(tmp_path: Path) -> None:
    transport = FakeTransport()
    settings, components = _components(tmp_path, transport, migrate=False)
    app = create_app(settings=settings, components=components)
    with TestClient(app) as client:
        assert client.get("/health/live").status_code == 200
        response = client.get("/health/ready")
        assert response.status_code == 503
        assert response.json()["error"]["code"] == "database_not_migrated"
        assert client.get("/api/v1/system/status").json()["database"] == "migration_required"


def test_query_provider_schema_and_reranker_errors_are_mapped(tmp_path: Path) -> None:
    transport = FakeTransport()
    settings, components = _components(tmp_path, transport)
    app = create_app(settings=settings, components=components)

    class ProviderError(Exception):
        def __init__(self, status_code):
            self.status_code = status_code

    class FailingTransport:
        def __init__(self, error):
            self.error = error

        def create(self, _payload):
            raise self.error

    class InvalidSchemaTransport:
        def create(self, _payload):
            return {"content": '{"answer":"missing fields"}'}

    with TestClient(app) as client:
        upload = client.post(
            "/api/v1/documents",
            files={"file": ("manual.txt", b"Reset procedure and power check.", "text/plain")},
        )
        assert _wait_for_job(client, upload.json()["job_id"])["status"] == "succeeded"

        for failure in (ProviderError(401), ProviderError(402), TimeoutError()):
            components.rag_service._transport_factory = (
                lambda failure=failure: FailingTransport(failure)
            )
            response = client.post(
                "/api/v1/query", json={"question": "How do I reset it?"}
            )
            assert response.status_code == 502
            assert response.json()["error"]["code"] == "generation_provider_error"

        components.rag_service._transport_factory = InvalidSchemaTransport
        schema = client.post(
            "/api/v1/query", json={"question": "How do I reset it?"}
        )
        assert schema.status_code == 502

        components.rag_service._transport_factory = (
            lambda: (_ for _ in ()).throw(
                QueryConfigurationError("OPENROUTER_API_KEY is not configured")
            )
        )
        missing_key = client.post(
            "/api/v1/query", json={"question": "How do I reset it?"}
        )
        assert missing_key.status_code == 503
        assert missing_key.json()["error"]["code"] == "generation_not_configured"

        components.search_service._reranker_factory = (
            lambda: (_ for _ in ()).throw(
                RerankerUnavailableError("fixed CUDA reranker is unavailable")
            )
        )
        reranker = client.post(
            "/api/v1/search",
            json={"question": "reset", "method": "reranker", "top_k": 1},
        )
        assert reranker.status_code == 503
        assert reranker.json()["error"]["code"] == "service_unavailable"
