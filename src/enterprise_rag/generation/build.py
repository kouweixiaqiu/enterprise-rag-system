"""Prepare, execute, and deterministically derive grounded generation artifacts."""

from __future__ import annotations

import argparse
from importlib.metadata import version
import json
from pathlib import Path
from typing import Any, Iterable, Sequence

from enterprise_rag.data.techqa_download import sha256_file
from enterprise_rag.dense.build import _read_json, _read_jsonl, _validate_inputs
from enterprise_rag.dense.config import load_dense_config
from enterprise_rag.dense.encoder import Encoder, SentenceTransformerEncoder
from enterprise_rag.dense.retrieval import (
    load_index,
    stable_search,
    validate_row_mapping,
)
from enterprise_rag.generation.client import (
    OpenRouterTransport,
    execute_requests,
    require_api_key,
)
from enterprise_rag.generation.config import (
    DEFAULT_CONFIG,
    GenerationConfig,
    load_generation_config,
)
from enterprise_rag.generation.context import (
    eligible_dev_questions,
    select_dense_context,
)
from enterprise_rag.generation.evaluation import (
    bad_case_queue,
    evaluate_one,
    summarize,
)
from enterprise_rag.generation.prompt import (
    SYSTEM_PROMPT,
    build_messages,
    response_format,
    response_schema,
)


class GenerationBuildError(ValueError):
    """Raised when generation inputs or saved responses violate their contract."""


def _canonical_sha(value: Any) -> str:
    import hashlib

    return hashlib.sha256(
        json.dumps(
            value, ensure_ascii=False, sort_keys=True, separators=(",", ":")
        ).encode()
    ).hexdigest()


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    temporary = path.with_name(path.name + ".part")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def _write_jsonl(path: Path, records: Iterable[dict[str, Any]]) -> None:
    temporary = path.with_name(path.name + ".part")
    with temporary.open("w", encoding="utf-8", newline="\n") as stream:
        for record in records:
            stream.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n")
    temporary.replace(path)


def _validate_upstream(
    config: GenerationConfig,
) -> tuple[
    list[dict[str, Any]], list[dict[str, Any]], Any, Any, Any, dict[str, Any]
]:
    dense_config = load_dense_config(config.inputs["dense_config"])
    chunks, questions, retrieval_manifest = _validate_inputs(dense_config)
    if (
        dense_config.inputs.chunks != config.inputs["chunks"]
        or dense_config.inputs.questions != config.inputs["questions"]
        or dense_config.inputs.retrieval_manifest
        != config.inputs["retrieval_manifest"]
    ):
        raise GenerationBuildError("generation and Dense input paths differ")
    dense_manifest = _read_json(config.inputs["dense_manifest"])
    if dense_manifest.get("dense_config_fingerprint") != dense_config.fingerprint():
        raise GenerationBuildError("Dense config fingerprint mismatch")
    if (
        dense_manifest.get("inputs", {}).get("chunks", {}).get("sha256")
        != sha256_file(config.inputs["chunks"])
    ):
        raise GenerationBuildError("Dense manifest chunks SHA mismatch")
    if (
        dense_manifest.get("inputs", {}).get("questions", {}).get("sha256")
        != sha256_file(config.inputs["questions"])
    ):
        raise GenerationBuildError("Dense manifest questions SHA mismatch")
    index_path = dense_config.outputs.path("index")
    mapping_path = dense_config.outputs.path("row_mapping")
    outputs = dense_manifest.get("outputs", {})
    if (
        outputs.get("index", {}).get("sha256") != sha256_file(index_path)
        or outputs.get("row_mapping", {}).get("sha256")
        != sha256_file(mapping_path)
    ):
        raise GenerationBuildError("Dense index or row mapping SHA mismatch")
    index = load_index(index_path)
    mapping = _read_jsonl(mapping_path)
    validate_row_mapping(chunks, mapping)
    if index.ntotal != len(chunks) or index.d != dense_config.model.expected_dimension:
        raise GenerationBuildError("Dense index shape mismatch")
    reranker_manifest = _read_json(config.inputs["reranker_manifest"])
    if reranker_manifest.get("model", {}).get("model_revision") != (
        "75bc78764e5eeb49e6a4a085e65eb2985ce82320"
    ):
        raise GenerationBuildError("fifth-stage reranker manifest mismatch")
    return (
        chunks, questions, index, dense_config, retrieval_manifest, dense_manifest
    )


def build_request_records(
    *,
    config: GenerationConfig,
    questions: Sequence[dict[str, Any]],
    chunks: Sequence[dict[str, Any]],
    rankings: Sequence[Sequence[tuple[int, float]]],
) -> list[dict[str, Any]]:
    if len(questions) != len(rankings):
        raise GenerationBuildError("question/ranking counts differ")
    records = []
    model, provider = config.section("model"), config.section("provider")
    top_k = config.section("retrieval")["context_document_top_k"]
    for question, ranking in zip(questions, rankings):
        sources = select_dense_context(ranking, chunks, document_top_k=top_k)
        source_ids = [source["source_id"] for source in sources]
        api_request = {
            "model": model["model_id"],
            "messages": build_messages(question["question"], sources),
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
        identity = {
            "question_id": question["question_id"],
            "context_sources": sources,
            "api_request": api_request,
            "config_fingerprint": config.fingerprint(),
        }
        records.append({**identity, "request_sha256": _canonical_sha(identity)})
    return records


def prepare_generation_requests(
    config_path: Path = DEFAULT_CONFIG,
    *,
    output_directory: Path | None = None,
    encoder: Encoder | None = None,
) -> tuple[GenerationConfig, list[dict[str, Any]], list[dict[str, Any]]]:
    config = load_generation_config(config_path)
    chunks, all_questions, index, dense_config, _, _ = _validate_upstream(config)
    questions = eligible_dev_questions(all_questions)
    if not questions or any(question["split"] != "dev" for question in questions):
        raise GenerationBuildError("generation set must be non-empty eligible DEV")
    if encoder is None:
        encoder = SentenceTransformerEncoder(
            dense_config.model, dense_config.outputs.model_cache
        )
    query_vectors = encoder.encode_questions(
        [question["question"] for question in questions]
    )
    rankings = stable_search(index, query_vectors)
    requests = build_request_records(
        config=config, questions=questions, chunks=chunks, rankings=rankings
    )
    directory = output_directory or config.outputs["directory"]
    directory.mkdir(parents=True, exist_ok=True)
    _write_jsonl(directory / config.outputs["requests"], requests)
    return config, questions, requests


def _read_records(path: Path) -> list[dict[str, Any]]:
    return _read_jsonl(path)


def run_online(
    config: GenerationConfig,
    requests: list[dict[str, Any]],
    *,
    responses_path: Path,
    smoke_only: bool = False,
    transport: Any | None = None,
) -> list[dict[str, Any]]:
    selected = requests
    if smoke_only:
        selected = [request for request in requests if request["question_id"] == "DEV_Q000"]
        if len(selected) != 1:
            raise GenerationBuildError("DEV_Q000 smoke request is missing")
    if transport is None:
        provider = config.section("provider")
        key = require_api_key(provider["api_key_environment"])
        transport = OpenRouterTransport(
            api_key=key,
            base_url=provider["base_url"],
            timeout=provider["timeout_seconds"],
        )
    return execute_requests(
        selected,
        config_fingerprint=config.fingerprint(),
        responses_path=responses_path,
        transport=transport,
        max_attempts=config.section("provider")["max_attempts"],
    )


def derive_generation_artifacts(
    config_path: Path = DEFAULT_CONFIG,
    *,
    requests_path: Path,
    responses_path: Path,
    output_directory: Path,
) -> dict[str, Any]:
    config = load_generation_config(config_path)
    _, all_questions, _, _, retrieval_manifest, dense_manifest = (
        _validate_upstream(config)
    )
    questions = eligible_dev_questions(all_questions)
    requests, responses = _read_records(requests_path), _read_records(responses_path)
    expected_ids = [question["question_id"] for question in questions]
    if [request.get("question_id") for request in requests] != expected_ids:
        raise GenerationBuildError("request file does not match eligible DEV order")
    if [response.get("question_id") for response in responses] != expected_ids:
        raise GenerationBuildError("response file is incomplete or out of order")
    for request, response in zip(requests, responses):
        identity = {key: request[key] for key in (
            "question_id", "context_sources", "api_request", "config_fingerprint"
        )}
        if (
            request["config_fingerprint"] != config.fingerprint()
            or request["request_sha256"] != _canonical_sha(identity)
            or response.get("request_sha256") != request["request_sha256"]
            or response.get("config_fingerprint") != config.fingerprint()
        ):
            raise GenerationBuildError("request/response fingerprint mismatch")
    results = [
        evaluate_one(question, request, response)
        for question, request, response in zip(questions, requests, responses)
    ]
    groups = {
        "full_dev_generation": results,
        "decontaminated_dev_generation": [
            row for row in results if not row["is_train_duplicate"]
        ],
    }
    summary = {
        "schema_version": 1,
        "metrics": {name: summarize(rows) for name, rows in groups.items()},
    }
    bad_cases = bad_case_queue(results)
    output_directory.mkdir(parents=True, exist_ok=True)
    output_paths = {
        "results": output_directory / config.outputs["results"],
        "summary": output_directory / config.outputs["summary"],
        "bad_cases": output_directory / config.outputs["bad_cases"],
    }
    _write_jsonl(output_paths["results"], results)
    _write_json(output_paths["summary"], summary)
    _write_jsonl(output_paths["bad_cases"], bad_cases)
    prompt_sha = _canonical_sha(SYSTEM_PROMPT)
    schema_sha = _canonical_sha(response_schema(["S1", "S2", "S3", "S4", "S5"]))
    numeric_costs = [
        response["cost"] for response in responses
        if isinstance(response.get("cost"), (int, float))
    ]
    manifest = {
        "schema_version": 1,
        "inputs": {
            "chunks_sha256": sha256_file(config.inputs["chunks"]),
            "questions_sha256": sha256_file(config.inputs["questions"]),
            "retrieval_config_fingerprint": retrieval_manifest["chunking"][
                "config_fingerprint"
            ],
            "dense_config_fingerprint": dense_manifest["dense_config_fingerprint"],
            "dense_manifest_sha256": sha256_file(config.inputs["dense_manifest"]),
            "reranker_manifest_sha256": sha256_file(
                config.inputs["reranker_manifest"]
            ),
            "reranker_commit": config.section("upstream")["reranker_commit"],
            "reranker_not_selected_reason": config.section("upstream")[
                "reranker_not_selected_reason"
            ],
        },
        "generation_config": config.raw,
        "generation_config_fingerprint": config.fingerprint(),
        "prompt_sha256": prompt_sha,
        "response_schema_sha256": schema_sha,
        "reproducibility_boundary": (
            "Saved responses are fixed inputs; external LLM re-calls are not "
            "guaranteed byte-identical despite temperature=0 and seed=42."
        ),
        "counts": {
            "full_dev_generation": len(results),
            "decontaminated_dev_generation": len(groups[
                "decontaminated_dev_generation"
            ]),
            "bad_cases": len(bad_cases),
        },
        "returned_models": sorted({
            response["returned_model"] for response in responses
            if response.get("returned_model")
        }),
        "returned_providers": sorted({
            response["returned_provider"] for response in responses
            if response.get("returned_provider")
        }),
        "usage": {
            key: sum(
                int(response.get(key) or 0) for response in responses
            )
            for key in ("prompt_tokens", "completion_tokens", "total_tokens")
        },
        "api_returned_total_cost": (
            round(sum(numeric_costs), 12) if len(numeric_costs) == len(responses)
            else None
        ),
        "evaluation": summary["metrics"],
        "software": {
            "python": __import__("platform").python_version(),
            "openai": version("openai"),
        },
        "outputs": {
            "requests_sha256": sha256_file(requests_path),
            "responses_sha256": sha256_file(responses_path),
            **{
                f"{name}_sha256": sha256_file(path)
                for name, path in output_paths.items()
            },
        },
    }
    manifest_path = output_directory / config.outputs["manifest"]
    _write_json(manifest_path, manifest)
    return {
        "summary": summary,
        "manifest": manifest,
        "file_sha256": {
            **{name: sha256_file(path) for name, path in output_paths.items()},
            "manifest": sha256_file(manifest_path),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build the fixed grounded answer generation baseline."
    )
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--output-directory", type=Path)
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--online", action="store_true")
    parser.add_argument("--smoke-only", action="store_true")
    parser.add_argument("--derive-only", action="store_true")
    parser.add_argument("--requests", type=Path)
    parser.add_argument("--responses", type=Path)
    args = parser.parse_args()
    config = load_generation_config(args.config)
    directory = args.output_directory or config.outputs["directory"]
    requests_path = args.requests or directory / config.outputs["requests"]
    responses_path = args.responses or directory / config.outputs["responses"]
    if args.derive_only:
        result = derive_generation_artifacts(
            args.config,
            requests_path=requests_path,
            responses_path=responses_path,
            output_directory=directory,
        )
        print(json.dumps(result, sort_keys=True))
        return
    config, _, requests = prepare_generation_requests(
        args.config, output_directory=directory
    )
    print(json.dumps({
        "generation_requests": len(requests),
        "requests_sha256": sha256_file(requests_path),
    }, sort_keys=True))
    if args.prepare_only:
        return
    if not args.online:
        raise GenerationBuildError("use --online or --prepare-only explicitly")
    run_online(
        config,
        requests,
        responses_path=responses_path,
        smoke_only=args.smoke_only,
    )
    if not args.smoke_only:
        result = derive_generation_artifacts(
            args.config,
            requests_path=requests_path,
            responses_path=responses_path,
            output_directory=directory,
        )
        print(json.dumps(result, sort_keys=True))
