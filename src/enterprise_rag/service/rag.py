from __future__ import annotations

from typing import Any, Callable

from enterprise_rag.generation.client import (
    GenerationClientError,
    OpenRouterTransport,
    Transport,
    require_api_key,
)
from enterprise_rag.generation.config import load_generation_config
from enterprise_rag.generation.context import select_dense_context
from enterprise_rag.generation.evaluation import parse_grounded_response
from enterprise_rag.generation.prompt import build_messages, response_format
from enterprise_rag.service.search import SearchService


class QueryConfigurationError(RuntimeError):
    pass


class QueryProviderError(RuntimeError):
    pass


class QuerySchemaError(RuntimeError):
    pass


class RagService:
    def __init__(
        self,
        search_service: SearchService,
        *,
        transport_factory: Callable[[], Transport] | None = None,
    ) -> None:
        self.search_service = search_service
        self.config = load_generation_config(
            search_service.snapshot_manager.settings.generation_config
        )
        self._transport_factory = transport_factory or self._default_transport

    def _default_transport(self) -> Transport:
        provider = self.config.section("provider")
        try:
            api_key = require_api_key(provider["api_key_environment"])
        except GenerationClientError as exc:
            raise QueryConfigurationError(
                "OPENROUTER_API_KEY is not configured"
            ) from exc
        return OpenRouterTransport(
            api_key=api_key,
            base_url=provider["base_url"],
            timeout=provider["timeout_seconds"],
        )

    def query(self, question: str) -> dict[str, Any]:
        if not question.strip():
            raise ValueError("question must not be blank")
        snapshot = self.search_service.snapshot_manager.active()
        ranking = self.search_service.dense_ranking(question, snapshot)
        sources = select_dense_context(
            ranking,
            snapshot.chunks,
            document_top_k=5,
        )
        model = self.config.section("model")
        provider = self.config.section("provider")
        source_ids = [source["source_id"] for source in sources]
        payload = {
            "model": model["model_id"],
            "messages": build_messages(question, sources),
            "temperature": model["temperature"],
            "seed": model["seed"],
            "max_tokens": model["max_tokens"],
            "n": model["n"],
            "stream": model["stream"],
            "response_format": response_format(source_ids),
            "extra_body": {
                "provider": {"require_parameters": provider["require_parameters"]}
            },
        }
        try:
            response = self._transport_factory().create(payload)
        except QueryConfigurationError:
            raise
        except Exception as exc:
            status = getattr(exc, "status_code", None)
            raise QueryProviderError(
                f"generation provider request failed ({status or type(exc).__name__})"
            ) from exc
        parsed = parse_grounded_response(response.get("content"), sources)
        if not parsed["parse_success"]:
            raise QuerySchemaError("generation provider returned an invalid response")
        source_map = {source["source_id"]: source for source in sources}
        citations = []
        for source_id in parsed["valid_citations"]:
            source = source_map[source_id]
            chunk = next(
                item for item in snapshot.chunks if item["chunk_id"] == source["chunk_id"]
            )
            citations.append(
                {
                    "source_id": source_id,
                    "document_id": source["document_id"],
                    "chunk_id": source["chunk_id"],
                    "chunk_index": source["chunk_index"],
                    "original_filename": chunk["original_filename"],
                    "source_file": source["source_file"],
                    "start_char": chunk["start_char"],
                    "end_char": chunk["end_char"],
                    "text": source["text"],
                }
            )
        return {
            "answer": parsed["answer"],
            "citations": citations,
            "insufficient_context": parsed["insufficient_context"],
            "usage": {
                "prompt_tokens": response.get("prompt_tokens"),
                "completion_tokens": response.get("completion_tokens"),
                "total_tokens": response.get("total_tokens"),
                "cost": response.get("cost"),
            },
        }
