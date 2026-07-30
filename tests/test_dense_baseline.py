from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Sequence

import faiss
import numpy as np
import pytest

from enterprise_rag.data.techqa_download import sha256_file
from enterprise_rag.dense.build import (
    DenseBuildError,
    build_dense_baseline,
    load_dense_retriever,
)
from enterprise_rag.dense.encoder import prepare_queries, validate_embeddings
from enterprise_rag.dense.evaluation import (
    collapse_document_ranking,
    evaluate,
    question_groups,
    score_document_ranking,
)
from enterprise_rag.dense.retrieval import (
    DenseRetriever,
    build_index,
    load_index,
    row_mapping,
    save_index,
    stable_search,
)


def _normalized(values: list[list[float]]) -> np.ndarray:
    vectors = np.asarray(values, dtype=np.float32)
    return vectors / np.linalg.norm(vectors, axis=1, keepdims=True)


class FakeEncoder:
    dimension = 3
    max_seq_length = 8

    def __init__(self) -> None:
        self.passage_calls: list[list[str]] = []
        self.question_calls: list[list[str]] = []

    def _vectors(self, texts: Sequence[str]) -> np.ndarray:
        return _normalized(
            [
                [
                    float(sum(map(ord, text)) % 17 + 1),
                    float(len(text) % 11 + 1),
                    float((sum(map(ord, text)) + len(text)) % 7 + 1),
                ]
                for text in texts
            ]
        )

    def encode_passages(self, texts: Sequence[str]) -> np.ndarray:
        self.passage_calls.append(list(texts))
        return self._vectors(texts)

    def encode_questions(self, questions: Sequence[str]) -> np.ndarray:
        self.question_calls.append(list(questions))
        return self._vectors(questions)

    def token_lengths(
        self, texts: Sequence[str], *, is_query: bool
    ) -> list[int]:
        return [len(text.split()) + (2 if is_query else 0) for text in texts]


def _chunk(chunk_id: str, document_id: str, index: int, text: str) -> dict:
    return {
        "chunk_id": chunk_id,
        "document_id": document_id,
        "chunk_index": index,
        "text": text,
        "start_char": 0,
        "end_char": len(text),
        "source_file": f"{document_id}.txt",
    }


def _question(
    question_id: str,
    split: str,
    text: str,
    gold: str,
    *,
    duplicate: bool = False,
    answer: str = "answer",
) -> dict:
    return {
        "question_id": question_id,
        "split": split,
        "question": text,
        "answer": answer,
        "gold_document_id": gold,
        "is_train_duplicate": duplicate,
        "eligible_for_generation_evaluation": bool(answer),
    }


def _write_jsonl(path: Path, records: list[dict]) -> None:
    path.write_text(
        "".join(json.dumps(row, sort_keys=True) + "\n" for row in records),
        encoding="utf-8",
    )


def _fixture_config(tmp_path: Path) -> tuple[Path, list[dict], list[dict]]:
    tmp_path.mkdir(parents=True, exist_ok=True)
    chunks = [
        _chunk("c0", "d0", 0, "passage zero"),
        _chunk("c1", "d1", 0, "passage one"),
        _chunk("c2", "d1", 1, "passage two"),
    ]
    questions = [
        _question("TRAIN_Q001", "train", "train query", "d0"),
        _question(
            "DEV_Q001", "dev", "dev duplicate", "d1", duplicate=True
        ),
        _question(
            "DEV_Q002", "dev", "blank answer query", "d1", answer=""
        ),
    ]
    chunks_path = tmp_path / "chunks.jsonl"
    questions_path = tmp_path / "questions.jsonl"
    retrieval_manifest = tmp_path / "retrieval_manifest.json"
    _write_jsonl(chunks_path, chunks)
    _write_jsonl(questions_path, questions)
    retrieval_manifest.write_text(
        json.dumps(
            {
                "chunking": {"config_fingerprint": "retrieval-fingerprint"},
                "outputs": [
                    {
                        "kind": "chunks",
                        "sha256": sha256_file(chunks_path),
                    },
                    {
                        "kind": "retrieval_questions",
                        "sha256": sha256_file(questions_path),
                    },
                ],
            }
        ),
        encoding="utf-8",
    )
    config = tmp_path / "dense.toml"
    config.write_text(
        "\n".join(
            [
                "[model]",
                'model_id = "fake/model"',
                f'model_revision = "{"a" * 40}"',
                'license = "MIT"',
                'query_instruction = "instruction: "',
                "normalize_embeddings = true",
                'device = "cpu"',
                "batch_size = 2",
                "max_seq_length = 8",
                "expected_dimension = 3",
                "[index]",
                'index_type = "IndexFlatIP"',
                'metric = "cosine"',
                "[evaluation]",
                "recall_at = [1, 3, 5]",
                "top_document_ids = 2",
                "[inputs]",
                f'chunks = "{chunks_path}"',
                f'questions = "{questions_path}"',
                f'retrieval_manifest = "{retrieval_manifest}"',
                "[outputs]",
                f'index_directory = "{tmp_path / "index"}"',
                f'model_cache = "{tmp_path / "cache"}"',
                'index = "index.faiss"',
                'vectors = "vectors.npy"',
                'row_mapping = "mapping.jsonl"',
                'manifest = "manifest.json"',
                f'evaluation_directory = "{tmp_path / "eval"}"',
                'evaluation_summary = "summary.json"',
                'evaluation_results = "results.jsonl"',
                "[validation]",
                f"expected_chunks = {len(chunks)}",
                f"expected_questions = {len(questions)}",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    return config, chunks, questions


def test_query_instruction_is_added_exactly_once() -> None:
    instruction = "Represent: "
    assert prepare_queries(["question"], instruction) == ["Represent: question"]
    assert prepare_queries(["Represent: question"], instruction) == [
        "Represent: question"
    ]


def test_embedding_contract_uses_only_passage_text_and_question(
    tmp_path: Path,
) -> None:
    config, chunks, questions = _fixture_config(tmp_path)
    encoder = FakeEncoder()
    build_dense_baseline(config, encoder=encoder)

    assert encoder.passage_calls == [[chunk["text"] for chunk in chunks]]
    assert encoder.question_calls == [[q["question"] for q in questions]]
    assert all(
        q["answer"] not in encoder.question_calls[0]
        and q["gold_document_id"] not in encoder.question_calls[0]
        for q in questions
    )


def test_embedding_dtype_dimension_and_normalization() -> None:
    vectors = validate_embeddings(
        np.asarray([[0.6, 0.8]], dtype=np.float64), count=1, dimension=2
    )
    assert vectors.dtype == np.float32
    assert vectors.shape == (1, 2)
    assert np.linalg.norm(vectors[0]) == pytest.approx(1.0)
    with pytest.raises(ValueError, match="shape mismatch"):
        validate_embeddings(vectors, count=2, dimension=2)


def test_row_mapping_and_index_round_trip_are_stable(tmp_path: Path) -> None:
    chunks = [_chunk("c0", "d0", 0, "zero"), _chunk("c1", "d1", 0, "one")]
    mapping = row_mapping(chunks)
    assert [row["faiss_row_id"] for row in mapping] == [0, 1]
    vectors = _normalized([[1, 0, 0], [0, 1, 0]])
    index = build_index(vectors)
    before = stable_search(index, vectors)
    path = tmp_path / "index.faiss"
    save_index(path, index)
    assert stable_search(load_index(path), vectors) == before


def test_score_ties_use_faiss_row_id_ascending() -> None:
    vectors = _normalized([[1, 0], [1, 0], [0, 1]])
    ranking = stable_search(build_index(vectors), vectors[:1])[0]
    assert [row for row, _ in ranking[:2]] == [0, 1]


def test_document_collapse_and_hand_calculated_metrics() -> None:
    chunks = [
        _chunk("c0", "wrong", 0, "a"),
        _chunk("c1", "wrong", 1, "b"),
        _chunk("c2", "gold", 0, "c"),
    ]
    documents = collapse_document_ranking([(0, 1.0), (1, 0.9), (2, 0.8)], chunks)
    assert documents == ["wrong", "gold"]
    metrics = score_document_ranking("gold", documents, (1, 3, 5))
    assert metrics == {
        "gold_document_rank": 2,
        "reciprocal_rank": 0.5,
        "recall_at_1": 0,
        "recall_at_3": 1,
        "recall_at_5": 1,
    }


def test_dev_filters_and_blank_answer_remains_in_retrieval() -> None:
    questions = [
        _question("T", "train", "t", "d"),
        _question("D1", "dev", "d1", "d", duplicate=True),
        _question("D2", "dev", "d2", "d", answer=""),
    ]
    groups = question_groups(questions)
    assert [q["question_id"] for q in groups["full_dev"]] == ["D1", "D2"]
    assert [q["question_id"] for q in groups["decontaminated_dev"]] == ["D2"]
    assert groups["decontaminated_dev"][0]["answer"] == ""


def test_evaluation_uses_document_ranks() -> None:
    chunks = [_chunk("c0", "d0", 0, "a"), _chunk("c1", "d1", 0, "b")]
    questions = [
        _question("T", "train", "q", "d0"),
        _question("D", "dev", "q", "d1"),
    ]
    vectors = _normalized([[1, 0], [0, 1]])
    summary, rows = evaluate(
        index=build_index(vectors),
        query_vectors=vectors,
        questions=questions,
        chunks=chunks,
        recall_at=(1, 3, 5),
        top_document_ids=2,
    )
    assert summary["train"]["recall_at_1"] == 1.0
    assert summary["full_dev"]["mrr"] == 1.0
    assert rows[0]["top_document_ids"] == ["d0", "d1"]


def test_input_sha_dimension_and_index_count_fail_clearly(tmp_path: Path) -> None:
    config, _, _ = _fixture_config(tmp_path)
    chunks_path = tmp_path / "chunks.jsonl"
    chunks_path.write_text(chunks_path.read_text() + "\n", encoding="utf-8")
    with pytest.raises(DenseBuildError, match="SHA-256 mismatch"):
        build_dense_baseline(config, encoder=FakeEncoder())

    bad = FakeEncoder()
    bad.dimension = 2
    config, chunks, _ = _fixture_config(tmp_path / "other")
    with pytest.raises(DenseBuildError, match="encoder dimension mismatch"):
        build_dense_baseline(config, encoder=bad)

    index = faiss.IndexFlatIP(3)
    with pytest.raises(ValueError, match="index count"):
        DenseRetriever(
            index=index,
            chunks=chunks,
            mapping=row_mapping(chunks),
            encoder=FakeEncoder(),
        )


def test_invalid_model_revision_fails_clearly(tmp_path: Path) -> None:
    config, _, _ = _fixture_config(tmp_path)
    config.write_text(
        config.read_text().replace("a" * 40, "main"), encoding="utf-8"
    )
    with pytest.raises(ValueError, match="full lowercase 40-character SHA"):
        build_dense_baseline(config, encoder=FakeEncoder())


def test_stale_index_model_revision_fails_clearly(tmp_path: Path) -> None:
    config, _, _ = _fixture_config(tmp_path)
    build_dense_baseline(config, encoder=FakeEncoder())
    manifest_path = tmp_path / "index" / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["model"]["model_revision"] = "b" * 40
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    with pytest.raises(DenseBuildError, match="model revision mismatch"):
        load_dense_retriever(config, encoder=FakeEncoder())


def test_two_complete_fake_builds_are_byte_identical(tmp_path: Path) -> None:
    config, _, _ = _fixture_config(tmp_path)
    first = build_dense_baseline(config, encoder=FakeEncoder())
    second = build_dense_baseline(config, encoder=FakeEncoder())
    assert first["file_sha256"] == second["file_sha256"]
    assert first["manifest"] == second["manifest"]
