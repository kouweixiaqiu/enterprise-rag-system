"""Build and validate the fixed BGE + IndexFlatIP dense baseline."""

from __future__ import annotations

import argparse
from importlib.metadata import version
import json
import math
from pathlib import Path
from typing import Any, Iterable

import numpy as np

from enterprise_rag.data.techqa_download import sha256_file
from enterprise_rag.dense.config import (
    DEFAULT_CONFIG,
    DenseConfig,
    load_dense_config,
)
from enterprise_rag.dense.encoder import (
    Encoder,
    SentenceTransformerEncoder,
    validate_embeddings,
)
from enterprise_rag.dense.evaluation import evaluate
from enterprise_rag.dense.retrieval import (
    DenseRetriever,
    build_index,
    load_index,
    row_mapping,
    save_index,
    stable_search,
    validate_row_mapping,
)


class DenseBuildError(ValueError):
    """Raised when dense inputs or artifacts violate their contract."""


def _read_json(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise DenseBuildError(f"cannot read JSON {path}: {exc}") from exc
    if not isinstance(value, dict):
        raise DenseBuildError(f"{path} must contain a JSON object")
    return value


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    try:
        with path.open("r", encoding="utf-8") as stream:
            for line_number, line in enumerate(stream, 1):
                if not line.strip():
                    raise DenseBuildError(f"{path}:{line_number} is blank")
                record = json.loads(line)
                if not isinstance(record, dict):
                    raise DenseBuildError(
                        f"{path}:{line_number} must be a JSON object"
                    )
                records.append(record)
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise DenseBuildError(f"cannot read JSONL {path}: {exc}") from exc
    return records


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
            stream.write(
                json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n"
            )
    temporary.replace(path)


def _output_hash(manifest: dict[str, Any], kind: str) -> str:
    matches = [
        item
        for item in manifest.get("outputs", [])
        if isinstance(item, dict) and item.get("kind") == kind
    ]
    if len(matches) != 1 or not isinstance(matches[0].get("sha256"), str):
        raise DenseBuildError(f"retrieval manifest lacks {kind} checksum")
    return matches[0]["sha256"]


def _validate_inputs(
    config: DenseConfig,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    retrieval_manifest = _read_json(config.inputs.retrieval_manifest)
    expected_hashes = {
        config.inputs.chunks: _output_hash(retrieval_manifest, "chunks"),
        config.inputs.questions: _output_hash(
            retrieval_manifest, "retrieval_questions"
        ),
    }
    for path, expected in expected_hashes.items():
        actual = sha256_file(path)
        if actual != expected:
            raise DenseBuildError(
                f"input SHA-256 mismatch for {path}: {actual} != {expected}"
            )
    chunks = _read_jsonl(config.inputs.chunks)
    questions = _read_jsonl(config.inputs.questions)
    if len(chunks) != config.validation.expected_chunks:
        raise DenseBuildError(
            f"chunk snapshot count mismatch: {len(chunks)} != "
            f"{config.validation.expected_chunks}"
        )
    if len(questions) != config.validation.expected_questions:
        raise DenseBuildError(
            f"question snapshot count mismatch: {len(questions)} != "
            f"{config.validation.expected_questions}"
        )
    chunk_fields = {
        "chunk_id",
        "document_id",
        "chunk_index",
        "text",
        "start_char",
        "end_char",
        "source_file",
    }
    question_fields = {
        "question_id",
        "split",
        "question",
        "answer",
        "gold_document_id",
        "is_train_duplicate",
        "eligible_for_generation_evaluation",
    }
    for index, chunk in enumerate(chunks):
        if not chunk_fields.issubset(chunk) or not chunk["text"]:
            raise DenseBuildError(f"chunks[{index}] violates dense input schema")
    for index, question in enumerate(questions):
        if not question_fields.issubset(question) or not question["question"]:
            raise DenseBuildError(f"questions[{index}] violates dense input schema")
        if question["split"] not in {"train", "dev"}:
            raise DenseBuildError(f"questions[{index}].split is invalid")
    if len({chunk["chunk_id"] for chunk in chunks}) != len(chunks):
        raise DenseBuildError("chunk IDs must be unique")
    if len({q["question_id"] for q in questions}) != len(questions):
        raise DenseBuildError("question IDs must be unique")
    return chunks, questions, retrieval_manifest


def _nearest(values: list[int], percentile: int) -> int:
    return sorted(values)[max(1, math.ceil(len(values) * percentile / 100)) - 1]


def _token_stats(lengths: list[int], maximum: int) -> dict[str, Any]:
    if not lengths:
        raise DenseBuildError("cannot summarize empty token lengths")
    return {
        "minimum": min(lengths),
        "maximum": max(lengths),
        "average": round(sum(lengths) / len(lengths), 3),
        "percentiles_nearest_rank": {
            f"p{p}": _nearest(lengths, p) for p in (50, 90, 95, 99)
        },
        "model_max_seq_length": maximum,
        "truncated_count": sum(length > maximum for length in lengths),
        "truncation_rule": "token_length > model_max_seq_length",
    }


def _versions() -> dict[str, str]:
    return {
        package: version(package)
        for package in (
            "sentence-transformers",
            "transformers",
            "torch",
            "faiss-cpu",
            "numpy",
            "huggingface-hub",
        )
    }


def _assert_index_round_trip(path: Path, index: Any, vectors: np.ndarray) -> Any:
    save_index(path, index)
    reloaded = load_index(path)
    if reloaded.ntotal != index.ntotal or reloaded.d != index.d:
        raise DenseBuildError("reloaded FAISS index shape changed")
    probes = vectors[: min(3, len(vectors))]
    if stable_search(index, probes) != stable_search(reloaded, probes):
        raise DenseBuildError("FAISS results changed after save and reload")
    return reloaded


def build_dense_baseline(
    config_path: Path = DEFAULT_CONFIG,
    *,
    encoder: Encoder | None = None,
) -> dict[str, Any]:
    config = load_dense_config(config_path)
    chunks, questions, retrieval_manifest = _validate_inputs(config)
    if encoder is None:
        encoder = SentenceTransformerEncoder(
            config.model, config.outputs.model_cache
        )
    if encoder.dimension != config.model.expected_dimension:
        raise DenseBuildError(
            f"encoder dimension mismatch: {encoder.dimension} != "
            f"{config.model.expected_dimension}"
        )
    if encoder.max_seq_length != config.model.max_seq_length:
        raise DenseBuildError("encoder max_seq_length mismatch")

    # These comprehensions are the complete embedding input contract.
    passage_texts = [chunk["text"] for chunk in chunks]
    query_texts = [question["question"] for question in questions]
    passage_vectors = validate_embeddings(
        encoder.encode_passages(passage_texts),
        count=len(chunks),
        dimension=encoder.dimension,
    )
    query_vectors = validate_embeddings(
        encoder.encode_questions(query_texts),
        count=len(questions),
        dimension=encoder.dimension,
    )
    passage_lengths = encoder.token_lengths(passage_texts, is_query=False)
    query_lengths = encoder.token_lengths(query_texts, is_query=True)

    config.outputs.index_directory.mkdir(parents=True, exist_ok=True)
    config.outputs.evaluation_directory.mkdir(parents=True, exist_ok=True)
    vectors_path = config.outputs.path("vectors")
    np.save(vectors_path, passage_vectors, allow_pickle=False)
    mapping = row_mapping(chunks)
    validate_row_mapping(chunks, mapping)
    mapping_path = config.outputs.path("row_mapping")
    _write_jsonl(mapping_path, mapping)

    index = build_index(passage_vectors)
    if index.ntotal != len(chunks) or index.d != encoder.dimension:
        raise DenseBuildError("built FAISS index shape is invalid")
    index_path = config.outputs.path("index")
    index = _assert_index_round_trip(index_path, index, passage_vectors)

    summary, per_question = evaluate(
        index=index,
        query_vectors=query_vectors,
        questions=questions,
        chunks=chunks,
        recall_at=config.evaluation.recall_at,
        top_document_ids=config.evaluation.top_document_ids,
    )
    summary_payload = {
        "schema_version": 1,
        "evaluation_unit": "document_id",
        "metrics": summary,
    }
    summary_path = config.outputs.path("evaluation_summary")
    results_path = config.outputs.path("evaluation_results")
    _write_json(summary_path, summary_payload)
    _write_jsonl(results_path, per_question)

    retrieval_fingerprint = retrieval_manifest.get("chunking", {}).get(
        "config_fingerprint"
    )
    if not isinstance(retrieval_fingerprint, str):
        raise DenseBuildError("retrieval manifest lacks chunk config fingerprint")
    manifest = {
        "schema_version": 1,
        "inputs": {
            "chunks": {
                "path": str(config.inputs.chunks),
                "sha256": sha256_file(config.inputs.chunks),
            },
            "questions": {
                "path": str(config.inputs.questions),
                "sha256": sha256_file(config.inputs.questions),
            },
            "retrieval_manifest": {
                "path": str(config.inputs.retrieval_manifest),
                "sha256": sha256_file(config.inputs.retrieval_manifest),
            },
            "retrieval_config_fingerprint": retrieval_fingerprint,
        },
        "dense_config": config.fingerprint_payload(),
        "dense_config_fingerprint": config.fingerprint(),
        "model": {
            "model_id": config.model.model_id,
            "model_revision": config.model.model_revision,
            "license": config.model.license,
            "embedding_dimension": encoder.dimension,
            "max_seq_length": encoder.max_seq_length,
            "passage_input": "chunk.text only; no instruction",
            "query_input": "query_instruction + question only",
        },
        "software_versions": _versions(),
        "vectors": {
            "count": len(chunks),
            "dimension": encoder.dimension,
            "dtype": "float32",
            "normalization": "L2",
        },
        "index": {
            "type": "faiss.IndexFlatIP",
            "metric": config.index.metric,
            "ntotal": index.ntotal,
            "dimension": index.d,
            "tie_break": "faiss_row_id ascending",
        },
        "token_lengths": {
            "chunks": _token_stats(
                passage_lengths, config.model.max_seq_length
            ),
            "questions_with_query_instruction": _token_stats(
                query_lengths, config.model.max_seq_length
            ),
        },
        "evaluation": summary,
        "outputs": {
            "index": {
                "path": str(index_path),
                "sha256": sha256_file(index_path),
            },
            "vectors": {
                "path": str(vectors_path),
                "sha256": sha256_file(vectors_path),
            },
            "row_mapping": {
                "path": str(mapping_path),
                "sha256": sha256_file(mapping_path),
            },
            "evaluation_summary": {
                "path": str(summary_path),
                "sha256": sha256_file(summary_path),
            },
            "evaluation_results": {
                "path": str(results_path),
                "sha256": sha256_file(results_path),
            },
        },
    }
    manifest_path = config.outputs.path("manifest")
    _write_json(manifest_path, manifest)
    file_sha256 = {
        name: sha256_file(path)
        for name, path in {
            "index": index_path,
            "vectors": vectors_path,
            "row_mapping": mapping_path,
            "manifest": manifest_path,
            "evaluation_summary": summary_path,
            "evaluation_results": results_path,
        }.items()
    }
    return {
        "manifest": manifest,
        "file_sha256": file_sha256,
        "evaluation": summary,
    }


def load_dense_retriever(
    config_path: Path = DEFAULT_CONFIG,
    *,
    encoder: Encoder,
) -> DenseRetriever:
    """Load only artifacts whose inputs, config, model, and dimensions match."""
    config = load_dense_config(config_path)
    chunks, _, retrieval_manifest = _validate_inputs(config)
    manifest = _read_json(config.outputs.path("manifest"))
    if manifest.get("dense_config_fingerprint") != config.fingerprint():
        raise DenseBuildError("dense configuration fingerprint mismatch")
    model = manifest.get("model", {})
    if model.get("model_revision") != config.model.model_revision:
        raise DenseBuildError("model revision mismatch")
    if model.get("embedding_dimension") != encoder.dimension:
        raise DenseBuildError("model dimension mismatch")
    expected_retrieval = retrieval_manifest.get("chunking", {}).get(
        "config_fingerprint"
    )
    if (
        manifest.get("inputs", {}).get("retrieval_config_fingerprint")
        != expected_retrieval
    ):
        raise DenseBuildError("retrieval configuration fingerprint mismatch")
    for name in ("index", "row_mapping"):
        path = config.outputs.path(name)
        expected = manifest.get("outputs", {}).get(name, {}).get("sha256")
        if sha256_file(path) != expected:
            raise DenseBuildError(f"{name} artifact SHA-256 mismatch")
    mapping = _read_jsonl(config.outputs.path("row_mapping"))
    index = load_index(config.outputs.path("index"))
    return DenseRetriever(
        index=index, chunks=chunks, mapping=mapping, encoder=encoder
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    args = parser.parse_args()
    result = build_dense_baseline(args.config)
    print(
        json.dumps(
            {
                "evaluation": result["evaluation"],
                "file_sha256": result["file_sha256"],
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
