from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from enterprise_rag.data.techqa_download import sha256_file
from enterprise_rag.retrieval.build import (
    RetrievalBuildError,
    build_retrieval_dataset,
    build_retrieval_questions,
)


def _question(
    question_id: str,
    *,
    split: str,
    question: str,
    answer: str,
    gold_document_id: str,
) -> dict:
    return {
        "question_id": question_id,
        "question": question,
        "answer": answer,
        "gold_document_id": gold_document_id,
        "source_id_partition": split,
    }


def test_exact_dev_duplicate_and_blank_answer_contract() -> None:
    document_id = "document-1"
    questions = [
        _question(
            "TRAIN_Q001",
            split="train",
            question="Exact text",
            answer="Train answer",
            gold_document_id=document_id,
        ),
        _question(
            "DEV_Q001",
            split="dev",
            question="Exact text",
            answer="",
            gold_document_id=document_id,
        ),
        _question(
            "DEV_Q002",
            split="dev",
            question="exact text",
            answer="Dev answer",
            gold_document_id=document_id,
        ),
    ]

    output = build_retrieval_questions(questions, {document_id})
    by_id = {record["question_id"]: record for record in output}

    assert by_id["DEV_Q001"]["is_train_duplicate"] is True
    assert by_id["DEV_Q002"]["is_train_duplicate"] is False
    assert (
        by_id["DEV_Q001"]["eligible_for_generation_evaluation"] is False
    )
    assert by_id["DEV_Q001"]["gold_document_id"] == document_id
    assert len(output) == 3


def test_missing_gold_document_fails_clearly() -> None:
    questions = [
        _question(
            "DEV_Q001",
            split="dev",
            question="Question",
            answer="Answer",
            gold_document_id="missing",
        )
    ]

    with pytest.raises(RetrievalBuildError, match="missing document"):
        build_retrieval_questions(questions, {"existing"})


def _write_jsonl(path: Path, records: list[dict]) -> None:
    path.write_text(
        "".join(
            json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n"
            for record in records
        ),
        encoding="utf-8",
    )


def _document(text: str, source_file: str) -> dict:
    content_hash = hashlib.sha256(text.encode("utf-8")).hexdigest()
    return {
        "document_id": f"techqa-{content_hash}",
        "text": text,
        "content_sha256": content_hash,
        "source_filenames": [source_file],
    }


def _integration_config(tmp_path: Path) -> Path:
    documents_path = tmp_path / "documents.jsonl"
    questions_path = tmp_path / "questions.jsonl"
    first_manifest_path = tmp_path / "manifest.json"
    output_dir = tmp_path / "retrieval"

    documents = [
        _document(
            "First paragraph has words.\n\n"
            "Second paragraph has enough words to require chunking. "
            "It also has another sentence for a natural boundary.",
            "first.txt",
        ),
        _document("Small second document.", "second.txt"),
    ]
    _write_jsonl(documents_path, documents)
    _write_jsonl(
        questions_path,
        [
            {
                "question_id": "TRAIN_Q001",
                "question": "Repeated question",
                "answer": "Train answer",
                "gold_document_id": documents[0]["document_id"],
                "source_id_partition": "train",
            },
            {
                "question_id": "DEV_Q001",
                "question": "Repeated question",
                "answer": "",
                "gold_document_id": documents[1]["document_id"],
                "source_id_partition": "dev",
            },
        ],
    )
    first_manifest_path.write_text(
        json.dumps(
            {
                "outputs": [
                    {
                        "path": documents_path.name,
                        "sha256": sha256_file(documents_path),
                    },
                    {
                        "path": questions_path.name,
                        "sha256": sha256_file(questions_path),
                    },
                ]
            }
        ),
        encoding="utf-8",
    )
    config_path = tmp_path / "retrieval.toml"
    config_path.write_text(
        "\n".join(
            [
                "[inputs]",
                f'documents = "{documents_path}"',
                f'questions = "{questions_path}"',
                f'manifest = "{first_manifest_path}"',
                "",
                "[outputs]",
                f'directory = "{output_dir}"',
                'chunks = "chunks.jsonl"',
                'questions = "retrieval_questions.jsonl"',
                'manifest = "retrieval_manifest.json"',
                "",
                "[chunking]",
                'chunker_version = "paragraph-v1"',
                "target_chars = 45",
                "max_chars = 60",
                "overlap_chars = 10",
                "",
                "[validation]",
                "expected_documents = 2",
                "expected_train_questions = 1",
                "expected_dev_questions = 1",
                "",
            ]
        ),
        encoding="utf-8",
    )
    return config_path


def test_two_complete_builds_have_identical_file_hashes(
    tmp_path: Path,
) -> None:
    config_path = _integration_config(tmp_path)

    first = build_retrieval_dataset(config_path)
    second = build_retrieval_dataset(config_path)

    assert first["file_sha256"] == second["file_sha256"]
    assert first["manifest"] == second["manifest"]
    assert first["manifest"]["statistics"]["documents"] == 2
    assert (
        first["manifest"]["statistics"]["questions"][
            "cross_train_dev_exact_duplicates"
        ]
        == 1
    )
    assert first["manifest"]["statistics"]["blank_answer_question_ids"] == [
        "DEV_Q001"
    ]
    outputs = first["manifest"]["outputs"]
    assert [record["kind"] for record in outputs] == [
        "chunks",
        "retrieval_questions",
        "retrieval_manifest",
    ]
    assert all(len(record["sha256"]) == 64 for record in outputs)
