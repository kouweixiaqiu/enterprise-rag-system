from __future__ import annotations

import json
from pathlib import Path

import pytest

from enterprise_rag.data.techqa_prepare import (
    TechQADataError,
    build_processed_data,
    parse_train_json,
)


def _record(
    question_id: str,
    *,
    question: str,
    answer: str,
    filename: str | None,
    text: str | None,
    impossible: bool = False,
) -> dict:
    contexts = (
        []
        if filename is None or text is None
        else [{"filename": filename, "text": text}]
    )
    return {
        "id": question_id,
        "question": question,
        "answer": answer,
        "is_impossible": impossible,
        "contexts": contexts,
    }


def test_parse_train_json_accepts_verified_schema(tmp_path: Path) -> None:
    source = tmp_path / "train.json"
    expected = [
        _record(
            "Q2",
            question="How?",
            answer="Like this.",
            filename="doc.txt",
            text="Document",
        )
    ]
    source.write_text(json.dumps(expected), encoding="utf-8")

    assert parse_train_json(source) == expected


def test_parse_train_json_rejects_unknown_fields(tmp_path: Path) -> None:
    source = tmp_path / "train.json"
    record = _record(
        "Q1",
        question="How?",
        answer="Like this.",
        filename="doc.txt",
        text="Document",
    )
    record["unexpected"] = True
    source.write_text(json.dumps([record]), encoding="utf-8")

    with pytest.raises(TechQADataError, match="keys differ"):
        parse_train_json(source)


def test_exact_context_dedup_and_gold_mapping_are_deterministic() -> None:
    text = "Title: Shared document\n\nBody"
    records = [
        _record(
            "TRAIN_Q002",
            question="Second?",
            answer="Answer two",
            filename="second-name.txt",
            text=text,
        ),
        _record(
            "DEV_Q001",
            question="First?",
            answer="Answer one",
            filename="same.txt",
            text=text,
        ),
        _record(
            "DEV_Q003",
            question="Impossible?",
            answer="",
            filename=None,
            text=None,
            impossible=True,
        ),
    ]

    prepared = build_processed_data(
        records,
        corpus={"same.txt": text, "second-name.txt": text},
        revision="revision",
    )

    assert len(prepared.documents) == 1
    document = prepared.documents[0]
    assert document["text"] == text
    assert document["source_filenames"] == ["same.txt", "second-name.txt"]
    assert document["question_ids"] == ["DEV_Q001", "TRAIN_Q002"]
    assert [question["question_id"] for question in prepared.questions] == [
        "DEV_Q001",
        "TRAIN_Q002",
    ]
    assert {
        question["gold_document_id"] for question in prepared.questions
    } == {document["document_id"]}
    assert {
        question["source_id_partition"] for question in prepared.questions
    } == {"dev", "train"}
    assert prepared.statistics["duplicate_context_references"] == 1
    assert prepared.statistics["unanswerable_questions"] == 1


def test_context_must_match_preserved_corpus() -> None:
    records = [
        _record(
            "Q1",
            question="Question?",
            answer="Answer",
            filename="doc.txt",
            text="Context from train",
        )
    ]

    with pytest.raises(TechQADataError, match="differs from corpus"):
        build_processed_data(
            records,
            corpus={"doc.txt": "Different corpus text"},
            revision="revision",
        )
