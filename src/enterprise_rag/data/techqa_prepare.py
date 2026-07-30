"""Prepare the answerable subset of NVIDIA TechQA-RAG-Eval."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
import hashlib
from itertools import combinations
import json
from pathlib import Path, PurePosixPath
import re
from typing import Any, Iterable
import zipfile

from enterprise_rag.data.config import TechQAConfig, load_techqa_config
from enterprise_rag.data.techqa_download import (
    DEFAULT_CONFIG,
    RECEIPT_FILENAME,
    sha256_file,
)


TRAIN_FILENAME = "train.json"
CORPUS_FILENAME = "corpus.zip"
DOCUMENTS_FILENAME = "documents.jsonl"
QUESTIONS_FILENAME = "questions.jsonl"
MANIFEST_FILENAME = "manifest.json"
DATASET_CARD_FILENAME = "README.md"
DATASET_NAME = "TechQA-RAG-Eval"
SOURCE_SPLIT = "train"
EXPECTED_RECORD_KEYS = {
    "id",
    "question",
    "answer",
    "is_impossible",
    "contexts",
}
EXPECTED_CONTEXT_KEYS = {"filename", "text"}


class TechQADataError(ValueError):
    """Raised when the source snapshot violates the verified data contract."""


@dataclass(frozen=True)
class PreparedData:
    documents: tuple[dict[str, Any], ...]
    questions: tuple[dict[str, Any], ...]
    statistics: dict[str, Any]
    quality: dict[str, Any]


def _content_sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _id_partition(question_id: str) -> str:
    prefix, separator, _suffix = question_id.partition("_Q")
    return prefix.lower() if separator and prefix else "unknown"


def _validate_exact_keys(
    value: dict[str, Any],
    expected: set[str],
    location: str,
) -> None:
    actual = set(value)
    if actual != expected:
        raise TechQADataError(
            f"{location} keys differ from verified schema; "
            f"missing={sorted(expected - actual)}, extra={sorted(actual - expected)}"
        )


def parse_train_json(path: Path) -> list[dict[str, Any]]:
    """Parse and validate the actual five-field TechQA record schema."""
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise TechQADataError(f"cannot parse {path}: {exc}") from exc

    if not isinstance(payload, list):
        raise TechQADataError("train.json top level must be a list")

    records: list[dict[str, Any]] = []
    for index, value in enumerate(payload):
        location = f"record[{index}]"
        if not isinstance(value, dict):
            raise TechQADataError(f"{location} must be an object")
        _validate_exact_keys(value, EXPECTED_RECORD_KEYS, location)

        for field in ("id", "question", "answer"):
            if not isinstance(value[field], str):
                raise TechQADataError(f"{location}.{field} must be a string")
        if not value["id"].strip():
            raise TechQADataError(f"{location}.id must not be blank")
        if not isinstance(value["is_impossible"], bool):
            raise TechQADataError(f"{location}.is_impossible must be boolean")
        if not isinstance(value["contexts"], list):
            raise TechQADataError(f"{location}.contexts must be a list")

        for context_index, context in enumerate(value["contexts"]):
            context_location = f"{location}.contexts[{context_index}]"
            if not isinstance(context, dict):
                raise TechQADataError(f"{context_location} must be an object")
            _validate_exact_keys(context, EXPECTED_CONTEXT_KEYS, context_location)
            if not all(
                isinstance(context[field], str)
                for field in ("filename", "text")
            ):
                raise TechQADataError(
                    f"{context_location}.filename and .text must be strings"
                )

        records.append(value)

    identifiers = [record["id"] for record in records]
    duplicate_ids = sorted(
        identifier
        for identifier, count in Counter(identifiers).items()
        if count > 1
    )
    if duplicate_ids:
        raise TechQADataError(f"duplicate question ids: {duplicate_ids}")
    return records


def referenced_filenames(records: Iterable[dict[str, Any]]) -> set[str]:
    filenames: set[str] = set()
    for record in records:
        if record["is_impossible"]:
            continue
        contexts = record["contexts"]
        if len(contexts) != 1:
            raise TechQADataError(
                f"answerable question {record['id']} must have exactly one context; "
                f"found {len(contexts)}"
            )
        filename = contexts[0]["filename"]
        if not filename.strip():
            raise TechQADataError(
                f"answerable question {record['id']} has a blank context filename"
            )
        if not contexts[0]["text"].strip():
            raise TechQADataError(
                f"answerable question {record['id']} has blank context text"
            )
        filenames.add(filename)
    return filenames


def load_referenced_corpus(
    archive_path: Path,
    filenames: set[str],
) -> tuple[dict[str, str], dict[str, int]]:
    """Read only referenced documents while validating archive membership."""
    try:
        archive = zipfile.ZipFile(archive_path)
    except (OSError, zipfile.BadZipFile) as exc:
        raise TechQADataError(f"cannot open corpus archive: {exc}") from exc

    with archive:
        file_members = [
            info for info in archive.infolist() if not info.is_dir()
        ]
        by_basename: dict[str, zipfile.ZipInfo] = {}
        duplicate_basenames: list[str] = []
        for info in file_members:
            basename = PurePosixPath(info.filename).name
            if basename in by_basename:
                duplicate_basenames.append(basename)
            by_basename[basename] = info
        if duplicate_basenames:
            raise TechQADataError(
                "duplicate corpus archive basenames: "
                f"{sorted(set(duplicate_basenames))}"
            )

        missing = sorted(filenames - set(by_basename))
        if missing:
            raise TechQADataError(f"context files missing from corpus.zip: {missing}")

        corpus: dict[str, str] = {}
        for filename in sorted(filenames):
            try:
                corpus[filename] = archive.read(by_basename[filename]).decode("utf-8")
            except UnicodeDecodeError as exc:
                raise TechQADataError(
                    f"referenced corpus file is not UTF-8: {filename}"
                ) from exc

        archive_statistics = {
            "corpus_archive_files": len(file_members),
            "corpus_archive_empty_files": sum(
                info.file_size == 0 for info in file_members
            ),
            "referenced_corpus_files": len(corpus),
        }
    return corpus, archive_statistics


def build_processed_data(
    records: list[dict[str, Any]],
    corpus: dict[str, str],
    revision: str,
    archive_statistics: dict[str, int] | None = None,
) -> PreparedData:
    """Build deterministic document and question records from verified contexts."""
    answerable = [record for record in records if not record["is_impossible"]]
    unanswerable = [record for record in records if record["is_impossible"]]

    document_builders: dict[str, dict[str, Any]] = {}
    filename_hashes: dict[str, str] = {}
    document_hashes_by_partition: dict[str, set[str]] = defaultdict(set)
    questions: list[dict[str, Any]] = []
    for record in answerable:
        contexts = record["contexts"]
        if len(contexts) != 1:
            raise TechQADataError(
                f"answerable question {record['id']} must have exactly one context; "
                f"found {len(contexts)}"
            )
        context = contexts[0]
        filename = context["filename"]
        text = context["text"]
        if not filename.strip() or not text.strip():
            raise TechQADataError(
                f"answerable question {record['id']} has blank context data"
            )
        corpus_text = corpus.get(filename)
        if corpus_text is None:
            raise TechQADataError(
                f"answerable question {record['id']} references missing {filename}"
            )
        if corpus_text != text:
            raise TechQADataError(
                f"context text differs from corpus file for {record['id']}: {filename}"
            )

        content_hash = _content_sha256(text)
        previous_hash = filename_hashes.setdefault(filename, content_hash)
        if previous_hash != content_hash:
            raise TechQADataError(
                f"one source filename has multiple context texts: {filename}"
            )
        document_id = f"techqa-{content_hash}"
        document_hashes_by_partition[_id_partition(record["id"])].add(content_hash)
        builder = document_builders.setdefault(
            content_hash,
            {
                "document_id": document_id,
                "text": text,
                "content_sha256": content_hash,
                "source_filenames": set(),
                "question_ids": set(),
                "source": {
                    "dataset": DATASET_NAME,
                    "repository": "nvidia/TechQA-RAG-Eval",
                    "revision": revision,
                },
            },
        )
        builder["source_filenames"].add(filename)
        builder["question_ids"].add(record["id"])
        questions.append(
            {
                "question_id": record["id"],
                "question": record["question"],
                "answer": record["answer"],
                "gold_document_id": document_id,
                "source_context_filename": filename,
                "hugging_face_split": SOURCE_SPLIT,
                "source_id_partition": _id_partition(record["id"]),
            }
        )

    documents: list[dict[str, Any]] = []
    for content_hash in sorted(document_builders):
        builder = document_builders[content_hash]
        builder["source_filenames"] = sorted(builder["source_filenames"])
        builder["question_ids"] = sorted(builder["question_ids"])
        documents.append(builder)
    questions.sort(key=lambda item: item["question_id"])

    records_by_question_text: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for record in records:
        records_by_question_text[record["question"]].append(record)
    duplicate_record_groups = [
        group for group in records_by_question_text.values() if len(group) > 1
    ]
    duplicate_question_groups = [
        {
            "question_sha256": _content_sha256(question),
            "question_ids": sorted(record["id"] for record in group),
        }
        for question, group in records_by_question_text.items()
        if len(group) > 1
    ]
    duplicate_question_groups.sort(key=lambda item: item["question_sha256"])
    context_hash_counts = Counter(
        _content_sha256(record["contexts"][0]["text"])
        for record in answerable
    )
    statistics: dict[str, Any] = {
        "raw_question_records": len(records),
        "source_splits": {SOURCE_SPLIT: len(records)},
        "answerable_questions": len(answerable),
        "unanswerable_questions": len(unanswerable),
        "answerable_context_records": len(answerable),
        "unique_documents": len(documents),
        "duplicate_context_references": sum(
            count - 1 for count in context_hash_counts.values()
        ),
        "documents_referenced_by_multiple_questions": sum(
            count > 1 for count in context_hash_counts.values()
        ),
        "unique_context_filenames": len(filename_hashes),
        "unique_documents_by_source_id_partition": {
            partition: len(hashes)
            for partition, hashes in sorted(document_hashes_by_partition.items())
        },
        "document_overlap_by_source_id_partition_pair": {
            f"{left}|{right}": len(
                document_hashes_by_partition[left]
                & document_hashes_by_partition[right]
            )
            for left, right in combinations(
                sorted(document_hashes_by_partition),
                2,
            )
        },
        "source_id_partitions": {
            partition: {
                "records": sum(
                    _id_partition(record["id"]) == partition for record in records
                ),
                "answerable": sum(
                    _id_partition(record["id"]) == partition
                    and not record["is_impossible"]
                    for record in records
                ),
                "unanswerable": sum(
                    _id_partition(record["id"]) == partition
                    and record["is_impossible"]
                    for record in records
                ),
            }
            for partition in sorted(
                {_id_partition(record["id"]) for record in records}
            )
        },
    }
    if archive_statistics:
        statistics.update(archive_statistics)

    quality = {
        "blank_question_ids": sorted(
            record["id"] for record in records if not record["question"].strip()
        ),
        "blank_answer_ids_for_answerable_questions": sorted(
            record["id"] for record in answerable if not record["answer"].strip()
        ),
        "unanswerable_records_with_contexts": sorted(
            record["id"] for record in unanswerable if record["contexts"]
        ),
        "duplicate_question_text_group_count": len(duplicate_question_groups),
        "duplicate_question_record_excess": sum(
            len(group["question_ids"]) - 1 for group in duplicate_question_groups
        ),
        "duplicate_question_groups_crossing_id_partitions": sum(
            len({_id_partition(record["id"]) for record in group}) > 1
            for group in duplicate_record_groups
        ),
        "duplicate_question_groups_with_different_answers": sum(
            len({record["answer"] for record in group}) > 1
            for group in duplicate_record_groups
        ),
        "duplicate_question_groups_with_different_contexts": sum(
            len(
                {
                    json.dumps(
                        record["contexts"],
                        ensure_ascii=False,
                        sort_keys=True,
                    )
                    for record in group
                }
            )
            > 1
            for group in duplicate_record_groups
        ),
        "duplicate_question_text_groups": duplicate_question_groups,
    }
    return PreparedData(
        documents=tuple(documents),
        questions=tuple(questions),
        statistics=statistics,
        quality=quality,
    )


def _write_jsonl(path: Path, records: Iterable[dict[str, Any]]) -> None:
    temporary = path.with_name(f"{path.name}.part")
    with temporary.open("w", encoding="utf-8", newline="\n") as stream:
        for record in records:
            stream.write(
                json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n"
            )
    temporary.replace(path)


def _dataset_card_record_count(path: Path) -> int | None:
    if not path.exists():
        return None
    text = path.read_text(encoding="utf-8")
    match = re.search(r"\|\s*Record Count\s*\|\s*(\d+)", text, flags=re.IGNORECASE)
    return int(match.group(1)) if match else None


def _load_receipt(path: Path) -> dict[str, Any]:
    try:
        receipt = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise TechQADataError(f"cannot read download receipt: {exc}") from exc
    if not isinstance(receipt, dict):
        raise TechQADataError("download receipt must be an object")
    return receipt


def _verify_downloaded_files(raw_dir: Path, receipt: dict[str, Any]) -> None:
    records = receipt.get("files")
    if not isinstance(records, list) or not records:
        raise TechQADataError("download receipt has no source file records")
    for record in records:
        if not isinstance(record, dict):
            raise TechQADataError("download receipt file record must be an object")
        relative_name = record.get("path")
        expected_size = record.get("size_bytes")
        expected_sha256 = record.get("sha256")
        if (
            not isinstance(relative_name, str)
            or not isinstance(expected_size, int)
            or not isinstance(expected_sha256, str)
        ):
            raise TechQADataError("download receipt file record is incomplete")
        path = raw_dir / relative_name
        if not path.is_file():
            raise TechQADataError(f"downloaded source file is missing: {relative_name}")
        if path.stat().st_size != expected_size:
            raise TechQADataError(
                f"downloaded source file size changed: {relative_name}"
            )
        if sha256_file(path) != expected_sha256:
            raise TechQADataError(
                f"downloaded source file checksum changed: {relative_name}"
            )


def prepare_dataset(config_path: Path = DEFAULT_CONFIG) -> dict[str, Any]:
    """Validate the snapshot and write deterministic JSONL outputs plus manifest."""
    config: TechQAConfig = load_techqa_config(config_path)
    receipt = _load_receipt(config.raw_dir / RECEIPT_FILENAME)
    if receipt.get("resolved_revision") != config.revision:
        raise TechQADataError("download receipt revision differs from config")
    _verify_downloaded_files(config.raw_dir, receipt)

    records = parse_train_json(config.raw_dir / TRAIN_FILENAME)
    filenames = referenced_filenames(records)
    corpus, archive_statistics = load_referenced_corpus(
        config.raw_dir / CORPUS_FILENAME,
        filenames,
    )
    prepared = build_processed_data(
        records,
        corpus,
        config.revision,
        archive_statistics,
    )

    config.processed_dir.mkdir(parents=True, exist_ok=True)
    documents_path = config.processed_dir / DOCUMENTS_FILENAME
    questions_path = config.processed_dir / QUESTIONS_FILENAME
    _write_jsonl(documents_path, prepared.documents)
    _write_jsonl(questions_path, prepared.questions)

    declared_count = _dataset_card_record_count(
        config.raw_dir / DATASET_CARD_FILENAME
    )
    quality = dict(prepared.quality)
    quality["dataset_card_declared_record_count"] = declared_count
    quality["dataset_card_record_count_matches"] = (
        declared_count == prepared.statistics["raw_question_records"]
        if declared_count is not None
        else None
    )

    manifest = {
        "schema_version": 1,
        "dataset": DATASET_NAME,
        "source": {
            "repository": config.repository,
            "source_page": receipt.get("source_page"),
            "revision": config.revision,
            "repository_last_modified": receipt.get("repository_last_modified"),
            "retrieved_at": receipt.get("retrieved_at"),
            "license": receipt.get("license"),
            "license_evidence": receipt.get("license_evidence"),
            "files": receipt.get("files"),
            "hugging_face_split": SOURCE_SPLIT,
        },
        "processing": {
            "answerable_filter": "is_impossible == false",
            "context_contract": "exactly one correct context per answerable record",
            "deduplication": "exact UTF-8 context text SHA-256",
            "document_id": "techqa-<full context SHA-256>",
            "ordering": {
                "documents": "content_sha256 ascending",
                "questions": "question_id ascending",
            },
        },
        "statistics": prepared.statistics,
        "data_quality": quality,
        "outputs": [
            {
                "path": DOCUMENTS_FILENAME,
                "records": len(prepared.documents),
                "size_bytes": documents_path.stat().st_size,
                "sha256": sha256_file(documents_path),
            },
            {
                "path": QUESTIONS_FILENAME,
                "records": len(prepared.questions),
                "size_bytes": questions_path.stat().st_size,
                "sha256": sha256_file(questions_path),
            },
        ],
    }
    manifest_path = config.processed_dir / MANIFEST_FILENAME
    manifest_path.write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return manifest


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Prepare the answerable NVIDIA TechQA-RAG-Eval subset."
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_CONFIG,
        help=f"source configuration (default: {DEFAULT_CONFIG})",
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()
    manifest = prepare_dataset(args.config)
    print(json.dumps(manifest["statistics"], ensure_ascii=False, sort_keys=True))


if __name__ == "__main__":
    main()
