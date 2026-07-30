"""Build deterministic retrieval chunks and evaluation question contracts."""

from __future__ import annotations

import argparse
from copy import deepcopy
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Iterable

from enterprise_rag.data.techqa_download import sha256_file
from enterprise_rag.retrieval.chunking import (
    ChunkRecord,
    ChunkingError,
    chunk_document,
    validate_chunks,
)
from enterprise_rag.retrieval.config import (
    DEFAULT_CONFIG,
    RetrievalConfig,
    load_retrieval_config,
)


class RetrievalBuildError(ValueError):
    """Raised when input data violates the retrieval build contract."""


def _read_json(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise RetrievalBuildError(f"cannot read JSON {path}: {exc}") from exc
    if not isinstance(value, dict):
        raise RetrievalBuildError(f"{path} must contain a JSON object")
    return value


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    try:
        with path.open("r", encoding="utf-8") as stream:
            for line_number, line in enumerate(stream, start=1):
                if not line.strip():
                    raise RetrievalBuildError(
                        f"{path}:{line_number} is an empty JSONL line"
                    )
                value = json.loads(line)
                if not isinstance(value, dict):
                    raise RetrievalBuildError(
                        f"{path}:{line_number} must be a JSON object"
                    )
                records.append(value)
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise RetrievalBuildError(f"cannot read JSONL {path}: {exc}") from exc
    return records


def _manifest_output_hash(manifest: dict[str, Any], filename: str) -> str:
    outputs = manifest.get("outputs")
    if not isinstance(outputs, list):
        raise RetrievalBuildError("input manifest outputs must be a list")
    matches = [
        record
        for record in outputs
        if isinstance(record, dict) and record.get("path") == filename
    ]
    if len(matches) != 1 or not isinstance(matches[0].get("sha256"), str):
        raise RetrievalBuildError(
            f"input manifest has no unique checksum for {filename}"
        )
    return matches[0]["sha256"]


def _verify_inputs(config: RetrievalConfig, manifest: dict[str, Any]) -> None:
    for path in (config.inputs.documents, config.inputs.questions):
        expected = _manifest_output_hash(manifest, path.name)
        actual = sha256_file(path)
        if actual != expected:
            raise RetrievalBuildError(
                f"input checksum differs from first-stage manifest: {path}"
            )


def _required_string(record: dict[str, Any], field: str, location: str) -> str:
    value = record.get(field)
    if not isinstance(value, str):
        raise RetrievalBuildError(f"{location}.{field} must be a string")
    return value


def load_documents(path: Path) -> list[dict[str, Any]]:
    records = _read_jsonl(path)
    identifiers: set[str] = set()
    documents: list[dict[str, Any]] = []
    for index, record in enumerate(records):
        location = f"documents[{index}]"
        document_id = _required_string(record, "document_id", location)
        text = _required_string(record, "text", location)
        content_sha256 = _required_string(record, "content_sha256", location)
        source_filenames = record.get("source_filenames")
        if not document_id or document_id in identifiers:
            raise RetrievalBuildError(
                f"{location}.document_id is blank or duplicated"
            )
        if not text:
            raise RetrievalBuildError(f"{location}.text must not be empty")
        actual_content_hash = hashlib.sha256(text.encode("utf-8")).hexdigest()
        if content_sha256 != actual_content_hash:
            raise RetrievalBuildError(f"{location} content_sha256 is invalid")
        if document_id != f"techqa-{content_sha256}":
            raise RetrievalBuildError(f"{location} document_id is invalid")
        if (
            not isinstance(source_filenames, list)
            or len(source_filenames) != 1
            or not isinstance(source_filenames[0], str)
            or not source_filenames[0].strip()
        ):
            raise RetrievalBuildError(
                f"{location}.source_filenames must contain exactly one filename"
            )
        identifiers.add(document_id)
        documents.append(
            {
                "document_id": document_id,
                "text": text,
                "source_file": source_filenames[0],
            }
        )
    documents.sort(key=lambda record: record["document_id"])
    return documents


def load_questions(path: Path) -> list[dict[str, Any]]:
    records = _read_jsonl(path)
    identifiers: set[str] = set()
    questions: list[dict[str, Any]] = []
    for index, record in enumerate(records):
        location = f"questions[{index}]"
        values = {
            field: _required_string(record, field, location)
            for field in (
                "question_id",
                "question",
                "answer",
                "gold_document_id",
                "source_id_partition",
            )
        }
        if (
            not values["question_id"]
            or values["question_id"] in identifiers
        ):
            raise RetrievalBuildError(
                f"{location}.question_id is blank or duplicated"
            )
        if not values["question"]:
            raise RetrievalBuildError(f"{location}.question must not be empty")
        if values["source_id_partition"] not in {"train", "dev"}:
            raise RetrievalBuildError(
                f"{location}.source_id_partition must be train or dev"
            )
        identifiers.add(values["question_id"])
        questions.append(values)
    questions.sort(key=lambda record: record["question_id"])
    return questions


def build_retrieval_questions(
    questions: list[dict[str, Any]],
    document_ids: set[str],
) -> list[dict[str, Any]]:
    train_texts = {
        record["question"]
        for record in questions
        if record["source_id_partition"] == "train"
    }
    output: list[dict[str, Any]] = []
    for record in questions:
        gold_document_id = record["gold_document_id"]
        if gold_document_id not in document_ids:
            raise RetrievalBuildError(
                f"question {record['question_id']} references missing document "
                f"{gold_document_id}"
            )
        split = record["source_id_partition"]
        output.append(
            {
                "question_id": record["question_id"],
                "split": split,
                "question": record["question"],
                "answer": record["answer"],
                "gold_document_id": gold_document_id,
                "is_train_duplicate": (
                    split == "dev" and record["question"] in train_texts
                ),
                "eligible_for_generation_evaluation": bool(
                    record["answer"].strip()
                ),
            }
        )
    output.sort(key=lambda record: record["question_id"])
    return output


def _validate_current_counts(
    *,
    documents: list[dict[str, Any]],
    retrieval_questions: list[dict[str, Any]],
    config: RetrievalConfig,
) -> None:
    train_count = sum(
        record["split"] == "train" for record in retrieval_questions
    )
    dev_count = sum(record["split"] == "dev" for record in retrieval_questions)
    actual = {
        "documents": len(documents),
        "train_questions": train_count,
        "dev_questions": dev_count,
    }
    expected = {
        "documents": config.validation.expected_documents,
        "train_questions": config.validation.expected_train_questions,
        "dev_questions": config.validation.expected_dev_questions,
    }
    if actual != expected:
        raise RetrievalBuildError(
            f"accepted snapshot counts changed: actual={actual}, expected={expected}"
        )


def _write_jsonl(path: Path, records: Iterable[dict[str, Any]]) -> None:
    temporary = path.with_name(f"{path.name}.part")
    with temporary.open("w", encoding="utf-8", newline="\n") as stream:
        for record in records:
            stream.write(
                json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n"
            )
    temporary.replace(path)


def _nearest_rank(values: list[int], percentile: int) -> int:
    if not values:
        raise RetrievalBuildError("cannot calculate percentile of empty data")
    rank = max(1, math.ceil((percentile / 100) * len(values)))
    return sorted(values)[rank - 1]


def _chunk_statistics(chunks: list[ChunkRecord]) -> dict[str, Any]:
    lengths = [len(chunk.text) for chunk in chunks]
    if not lengths:
        raise RetrievalBuildError("retrieval build produced no chunks")
    return {
        "minimum": min(lengths),
        "maximum": max(lengths),
        "average": round(sum(lengths) / len(lengths), 3),
        "percentiles_nearest_rank": {
            "p50": _nearest_rank(lengths, 50),
            "p90": _nearest_rank(lengths, 90),
            "p95": _nearest_rank(lengths, 95),
            "p99": _nearest_rank(lengths, 99),
        },
    }


def _canonical_manifest_payload_hash(manifest: dict[str, Any]) -> str:
    payload = deepcopy(manifest)
    outputs = payload["outputs"]
    manifest_entries = [
        item for item in outputs if item.get("kind") == "retrieval_manifest"
    ]
    if len(manifest_entries) != 1:
        raise RetrievalBuildError("manifest must contain one self output entry")
    manifest_entries[0].pop("sha256", None)
    encoded = json.dumps(
        payload,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _write_manifest(path: Path, manifest: dict[str, Any]) -> None:
    temporary = path.with_name(f"{path.name}.part")
    temporary.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def build_retrieval_dataset(
    config_path: Path = DEFAULT_CONFIG,
) -> dict[str, Any]:
    config = load_retrieval_config(config_path)
    first_stage_manifest = _read_json(config.inputs.manifest)
    _verify_inputs(config, first_stage_manifest)
    documents = load_documents(config.inputs.documents)
    questions = load_questions(config.inputs.questions)
    retrieval_questions = build_retrieval_questions(
        questions,
        {document["document_id"] for document in documents},
    )
    _validate_current_counts(
        documents=documents,
        retrieval_questions=retrieval_questions,
        config=config,
    )

    chunks: list[ChunkRecord] = []
    try:
        for document in documents:
            document_chunks = chunk_document(
                document_id=document["document_id"],
                text=document["text"],
                source_file=document["source_file"],
                config=config.chunking,
            )
            validate_chunks(
                document["text"],
                document_chunks,
                config.chunking,
            )
            chunks.extend(document_chunks)
    except ChunkingError as exc:
        raise RetrievalBuildError(str(exc)) from exc
    chunks.sort(key=lambda chunk: (chunk.document_id, chunk.chunk_index))

    config.outputs.directory.mkdir(parents=True, exist_ok=True)
    _write_jsonl(
        config.outputs.chunks_path,
        (chunk.as_dict() for chunk in chunks),
    )
    _write_jsonl(config.outputs.questions_path, retrieval_questions)

    train_questions = [
        record for record in retrieval_questions if record["split"] == "train"
    ]
    dev_questions = [
        record for record in retrieval_questions if record["split"] == "dev"
    ]
    decontaminated_dev = [
        record for record in dev_questions if not record["is_train_duplicate"]
    ]
    blank_answer_ids = sorted(
        record["question_id"]
        for record in retrieval_questions
        if not record["eligible_for_generation_evaluation"]
    )
    manifest: dict[str, Any] = {
        "schema_version": 1,
        "inputs": [
            {
                "path": str(config.inputs.documents),
                "sha256": sha256_file(config.inputs.documents),
            },
            {
                "path": str(config.inputs.questions),
                "sha256": sha256_file(config.inputs.questions),
            },
            {
                "path": str(config.inputs.manifest),
                "sha256": sha256_file(config.inputs.manifest),
            },
        ],
        "chunking": {
            "chunker_version": config.chunking.chunker_version,
            "config": config.chunking.as_dict(),
            "config_fingerprint": config.chunking.fingerprint(),
            "interval_semantics": "[start_char, end_char)",
            "text_contract": (
                "chunk.text == document.text[start_char:end_char]"
            ),
        },
        "statistics": {
            "documents": len(documents),
            "chunks": len(chunks),
            "validated_document_intervals": len(documents),
            "chunk_lengths": _chunk_statistics(chunks),
            "questions": {
                "train": len(train_questions),
                "full_dev": len(dev_questions),
                "decontaminated_dev": len(decontaminated_dev),
                "cross_train_dev_exact_duplicates": sum(
                    record["is_train_duplicate"] for record in dev_questions
                ),
                "eligible_for_generation_evaluation": sum(
                    record["eligible_for_generation_evaluation"]
                    for record in retrieval_questions
                ),
            },
            "blank_answer_question_ids": blank_answer_ids,
        },
        "ordering": {
            "chunks": ["document_id", "chunk_index"],
            "questions": ["question_id"],
        },
        "outputs": [
            {
                "kind": "chunks",
                "path": config.outputs.chunks,
                "sha256": sha256_file(config.outputs.chunks_path),
            },
            {
                "kind": "retrieval_questions",
                "path": config.outputs.questions,
                "sha256": sha256_file(config.outputs.questions_path),
            },
            {
                "kind": "retrieval_manifest",
                "path": config.outputs.manifest,
                "sha256_scope": (
                    "canonical JSON with this entry's sha256 field omitted"
                ),
            },
        ],
    }
    manifest["outputs"][2]["sha256"] = _canonical_manifest_payload_hash(manifest)
    _write_manifest(config.outputs.manifest_path, manifest)

    return {
        "manifest": manifest,
        "file_sha256": {
            config.outputs.chunks: sha256_file(config.outputs.chunks_path),
            config.outputs.questions: sha256_file(config.outputs.questions_path),
            config.outputs.manifest: sha256_file(config.outputs.manifest_path),
        },
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Build retrieval chunks and evaluation question contracts."
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_CONFIG,
        help=f"retrieval build configuration (default: {DEFAULT_CONFIG})",
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()
    result = build_retrieval_dataset(args.config)
    print(
        json.dumps(
            {
                "statistics": result["manifest"]["statistics"],
                "file_sha256": result["file_sha256"],
            },
            ensure_ascii=False,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
