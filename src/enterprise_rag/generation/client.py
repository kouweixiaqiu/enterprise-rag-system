"""OpenRouter transport, bounded retries, and validated checkpoint recovery."""

from __future__ import annotations

import json
import os
from pathlib import Path
import time
from typing import Any, Callable, Iterable, Protocol


class GenerationClientError(RuntimeError):
    """Raised when online generation cannot safely continue."""


class Transport(Protocol):
    def create(self, payload: dict[str, Any]) -> dict[str, Any]: ...


def require_api_key(environment_name: str) -> str:
    key = os.environ.get(environment_name)
    if not key:
        raise GenerationClientError(
            f"{environment_name} is required for online generation"
        )
    return key


class OpenRouterTransport:
    def __init__(self, *, api_key: str, base_url: str, timeout: int) -> None:
        from openai import OpenAI

        self._client = OpenAI(
            api_key=api_key,
            base_url=base_url,
            timeout=float(timeout),
            max_retries=0,
        )

    def create(self, payload: dict[str, Any]) -> dict[str, Any]:
        response = self._client.chat.completions.create(**payload)
        choice = response.choices[0]
        usage = response.usage
        extra = response.model_extra or {}
        usage_extra = usage.model_extra if usage and usage.model_extra else {}
        return {
            "returned_model": response.model,
            "returned_provider": extra.get("provider"),
            "content": choice.message.content,
            "finish_reason": choice.finish_reason,
            "prompt_tokens": usage.prompt_tokens if usage else None,
            "completion_tokens": usage.completion_tokens if usage else None,
            "total_tokens": usage.total_tokens if usage else None,
            "cost": usage_extra.get("cost", extra.get("cost")),
        }


def _write_jsonl(path: Path, records: Iterable[dict[str, Any]]) -> None:
    temporary = path.with_name(path.name + ".part")
    with temporary.open("w", encoding="utf-8", newline="\n") as stream:
        for record in records:
            stream.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n")
    temporary.replace(path)


def _read_checkpoint(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    records = []
    with path.open("r", encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                raise GenerationClientError(
                    f"blank checkpoint line at {path}:{line_number}"
                )
            records.append(json.loads(line))
    return records


def _status_code(error: BaseException) -> int | None:
    value = getattr(error, "status_code", None)
    return value if isinstance(value, int) else None


def execute_requests(
    requests: list[dict[str, Any]],
    *,
    config_fingerprint: str,
    responses_path: Path,
    transport: Transport,
    max_attempts: int,
    sleep: Callable[[float], None] = time.sleep,
) -> list[dict[str, Any]]:
    existing = _read_checkpoint(responses_path)
    expected = {request["question_id"]: request for request in requests}
    completed: dict[str, dict[str, Any]] = {}
    for response in existing:
        identifier = response.get("question_id")
        request = expected.get(identifier)
        if (
            request is None
            or response.get("config_fingerprint") != config_fingerprint
            or response.get("request_sha256") != request["request_sha256"]
        ):
            raise GenerationClientError("checkpoint request/config fingerprint mismatch")
        if identifier in completed:
            raise GenerationClientError("checkpoint contains a duplicate response")
        completed[identifier] = response

    for request in requests:
        identifier = request["question_id"]
        if identifier in completed:
            continue
        payload = request["api_request"]
        last_error: BaseException | None = None
        for attempt in range(1, max_attempts + 1):
            try:
                online = transport.create(payload)
                record = {
                    "question_id": identifier,
                    "config_fingerprint": config_fingerprint,
                    "request_sha256": request["request_sha256"],
                    **online,
                    "error": None,
                }
                completed[identifier] = record
                ordered = [
                    completed[item["question_id"]]
                    for item in requests
                    if item["question_id"] in completed
                ]
                _write_jsonl(responses_path, ordered)
                break
            except Exception as exc:
                last_error = exc
                status = _status_code(exc)
                retryable = (
                    isinstance(exc, TimeoutError)
                    or type(exc).__name__ in {
                        "APITimeoutError", "ReadTimeout", "ConnectTimeout"
                    }
                    or status in {408, 429}
                    or (status is not None and 500 <= status <= 599)
                )
                if status in {401, 402, 403} or not retryable:
                    raise GenerationClientError(
                        f"non-retryable API failure for {identifier}: "
                        f"{type(exc).__name__} status={status}"
                    ) from exc
                if attempt < max_attempts:
                    sleep(float(attempt))
        else:
            raise GenerationClientError(
                f"API retry limit reached for {identifier}: "
                f"{type(last_error).__name__}"
            ) from last_error
    return [completed[request["question_id"]] for request in requests]
