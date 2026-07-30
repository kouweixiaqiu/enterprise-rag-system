from __future__ import annotations

import json
from pathlib import Path

import faiss
import numpy as np
import pytest

from enterprise_rag.data.techqa_download import sha256_file
from enterprise_rag.dense.config import load_dense_config
from enterprise_rag.dense.retrieval import save_index
from enterprise_rag.sparse.build import (
    SparseBuildError,
    build_sparse_hybrid_baseline,
    load_sparse_retriever,
)
from enterprise_rag.sparse.config import (
    BM25Config,
    HybridConfig,
    TokenizerConfig,
)
from enterprise_rag.sparse.evaluation import (
    comparison_summary,
    evaluate_rankings,
)
from enterprise_rag.sparse.hybrid import reciprocal_rank_fusion
from enterprise_rag.sparse.retrieval import (
    SparseRetriever,
    build_bm25_index,
    load_bm25_index,
    save_bm25_index,
    sparse_row_mapping,
    stable_sparse_ranking,
    validate_dense_sparse_alignment,
)
from enterprise_rag.sparse.tokenizer import SparseTokenizer


TOKENIZER_CONFIG = TokenizerConfig(
    version="techqa-word-v1",
    unicode_normalization="NFKC",
    lowercase=True,
    regex=r"(?u)\w+(?:[./:]\w+)*|\+\+|#",
)
BM25_CONFIG = BM25Config(
    implementation="bm25s",
    method="robertson",
    k1=1.5,
    b=0.75,
    backend="numpy",
    stemming=False,
    stopword_removal=False,
    license="MIT",
)
HYBRID_CONFIG = HybridConfig(rrf_k=60, dense_weight=1, sparse_weight=1)


def _write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, sort_keys=True), encoding="utf-8")


def _write_jsonl(path: Path, records: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "".join(json.dumps(record, sort_keys=True) + "\n" for record in records),
        encoding="utf-8",
    )


def _chunk(row: int, document_id: str, text: str) -> dict:
    return {
        "chunk_id": f"chunk-{row}",
        "document_id": document_id,
        "chunk_index": row,
        "text": text,
        "start_char": 0,
        "end_char": len(text),
        "source_file": f"{document_id}.txt",
    }


def _question(
    identifier: str,
    split: str,
    text: str,
    gold: str,
    *,
    duplicate: bool = False,
    answer: str = "answer",
) -> dict:
    return {
        "question_id": identifier,
        "split": split,
        "question": text,
        "answer": answer,
        "gold_document_id": gold,
        "is_train_duplicate": duplicate,
        "eligible_for_generation_evaluation": bool(answer),
    }


def _fixture(tmp_path: Path) -> tuple[Path, list[dict], list[dict]]:
    chunks = [
        _chunk(0, "d0", "alpha beta"),
        _chunk(1, "d1", "gamma delta"),
        _chunk(2, "d1", "alpha gamma"),
    ]
    questions = [
        _question("TRAIN_Q001", "train", "alpha", "d0"),
        _question(
            "DEV_Q001", "dev", "gamma", "d1", duplicate=True
        ),
        _question("DEV_Q002", "dev", "unknown", "d1", answer=""),
    ]
    chunks_path = tmp_path / "chunks.jsonl"
    questions_path = tmp_path / "questions.jsonl"
    retrieval_manifest_path = tmp_path / "retrieval_manifest.json"
    _write_jsonl(chunks_path, chunks)
    _write_jsonl(questions_path, questions)
    _write_json(
        retrieval_manifest_path,
        {
            "chunking": {"config_fingerprint": "retrieval-fingerprint"},
            "outputs": [
                {"kind": "chunks", "sha256": sha256_file(chunks_path)},
                {
                    "kind": "retrieval_questions",
                    "sha256": sha256_file(questions_path),
                },
            ],
        },
    )

    dense_dir = tmp_path / "dense"
    dense_dir.mkdir()
    dense_config_path = tmp_path / "dense.toml"
    dense_config_path.write_text(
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
                "expected_dimension = 2",
                "[index]",
                'index_type = "IndexFlatIP"',
                'metric = "cosine"',
                "[evaluation]",
                "recall_at = [1, 3, 5]",
                "top_document_ids = 2",
                "[inputs]",
                f'chunks = "{chunks_path}"',
                f'questions = "{questions_path}"',
                f'retrieval_manifest = "{retrieval_manifest_path}"',
                "[outputs]",
                f'index_directory = "{dense_dir}"',
                f'model_cache = "{tmp_path / "cache"}"',
                'index = "index.faiss"',
                'vectors = "vectors.npy"',
                'row_mapping = "mapping.jsonl"',
                'manifest = "manifest.json"',
                f'evaluation_directory = "{dense_dir}"',
                'evaluation_summary = "summary.json"',
                'evaluation_results = "results.jsonl"',
                "[validation]",
                "expected_chunks = 3",
                "expected_questions = 3",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    vectors = np.asarray([[1, 0], [0, 1], [0.7, 0.7]], dtype=np.float32)
    vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
    np.save(dense_dir / "vectors.npy", vectors, allow_pickle=False)
    index = faiss.IndexFlatIP(2)
    index.add(vectors)
    save_index(dense_dir / "index.faiss", index)
    dense_mapping = [
        {
            "faiss_row_id": row,
            "chunk_id": chunk["chunk_id"],
            "document_id": chunk["document_id"],
            "chunk_index": chunk["chunk_index"],
        }
        for row, chunk in enumerate(chunks)
    ]
    _write_jsonl(dense_dir / "mapping.jsonl", dense_mapping)
    dense_config = load_dense_config(dense_config_path)
    _write_json(
        dense_dir / "manifest.json",
        {
            "dense_config_fingerprint": dense_config.fingerprint(),
            "inputs": {"chunks": {"sha256": sha256_file(chunks_path)}},
            "outputs": {
                "index": {
                    "path": str(dense_dir / "index.faiss"),
                    "sha256": sha256_file(dense_dir / "index.faiss"),
                },
                "vectors": {
                    "path": str(dense_dir / "vectors.npy"),
                    "sha256": sha256_file(dense_dir / "vectors.npy"),
                },
                "row_mapping": {
                    "path": str(dense_dir / "mapping.jsonl"),
                    "sha256": sha256_file(dense_dir / "mapping.jsonl"),
                },
            },
        },
    )
    group_metrics = {
        "train": {
            "questions": 1,
            "recall_at_1": 1.0,
            "recall_at_3": 1.0,
            "recall_at_5": 1.0,
            "mrr": 1.0,
        },
        "full_dev": {
            "questions": 2,
            "recall_at_1": 0.5,
            "recall_at_3": 1.0,
            "recall_at_5": 1.0,
            "mrr": 0.75,
        },
        "decontaminated_dev": {
            "questions": 1,
            "recall_at_1": 0.0,
            "recall_at_3": 1.0,
            "recall_at_5": 1.0,
            "mrr": 0.5,
        },
    }
    _write_json(dense_dir / "summary.json", {"metrics": group_metrics})

    config_path = tmp_path / "sparse.toml"
    config_path.write_text(
        "\n".join(
            [
                "[bm25]",
                'implementation = "bm25s"',
                'method = "robertson"',
                "k1 = 1.5",
                "b = 0.75",
                'backend = "numpy"',
                "stemming = false",
                "stopword_removal = false",
                'license = "MIT"',
                "[tokenizer]",
                'version = "techqa-word-v1"',
                'unicode_normalization = "NFKC"',
                "lowercase = true",
                r'regex = "(?u)\\w+(?:[./:]\\w+)*|\\+\\+|#"',
                "[hybrid]",
                "rrf_k = 60",
                "dense_weight = 1",
                "sparse_weight = 1",
                "[evaluation]",
                "recall_at = [1, 3, 5]",
                "top_document_ids = 2",
                "[inputs]",
                f'chunks = "{chunks_path}"',
                f'questions = "{questions_path}"',
                f'retrieval_manifest = "{retrieval_manifest_path}"',
                f'dense_config = "{dense_config_path}"',
                f'dense_manifest = "{dense_dir / "manifest.json"}"',
                f'dense_evaluation_summary = "{dense_dir / "summary.json"}"',
                "[outputs]",
                f'index_directory = "{tmp_path / "default-index"}"',
                f'evaluation_directory = "{tmp_path / "default-eval"}"',
                'row_mapping = "row_mapping.jsonl"',
                'manifest = "manifest.json"',
                'bm25_summary = "bm25-summary.json"',
                'bm25_results = "bm25-results.jsonl"',
                'hybrid_summary = "hybrid-summary.json"',
                'hybrid_results = "hybrid-results.jsonl"',
                'comparison_summary = "comparison.json"',
                "[validation]",
                "expected_chunks = 3",
                "expected_questions = 3",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    return config_path, chunks, questions


def _dense_rankings() -> list[list[tuple[int, float]]]:
    return [
        [(0, 0.9), (2, 0.8), (1, 0.7)],
        [(1, 0.9), (2, 0.8), (0, 0.7)],
        [(0, 0.0), (1, 0.0), (2, 0.0)],
    ]


def test_tokenizer_nfkc_lowercase_and_fixed_regex() -> None:
    tokenizer = SparseTokenizer(TOKENIZER_CONFIG)
    assert tokenizer.tokenize("ＡＢＣ C++ Foo/Bar:V1 x.y #") == [
        "abc",
        "c",
        "++",
        "foo/bar:V1".lower(),
        "x.y",
        "#",
    ]


def test_documents_and_queries_share_the_same_tokenizer() -> None:
    tokenizer = SparseTokenizer(TOKENIZER_CONFIG)
    assert tokenizer.tokenize_many(["Alpha/Beta"]) == [
        tokenizer.tokenize("Alpha/Beta")
    ]


def test_fixed_bm25_parameters_and_stable_mapping() -> None:
    index, vocabulary = build_bm25_index(
        [["alpha"], ["beta"]], BM25_CONFIG
    )
    assert (index.method, index.k1, index.b, index.backend) == (
        "robertson",
        1.5,
        0.75,
        "numpy",
    )
    assert list(vocabulary) == ["alpha", "beta", ""]
    chunks = [_chunk(0, "d0", "a"), _chunk(1, "d1", "b")]
    assert [row["sparse_row_id"] for row in sparse_row_mapping(chunks)] == [0, 1]


def test_bm25_save_load_scores_and_ties_are_stable(tmp_path: Path) -> None:
    index, _ = build_bm25_index(
        [["alpha"], ["beta"], ["gamma"]], BM25_CONFIG
    )
    before = stable_sparse_ranking(index, ["unknown"])
    save_bm25_index(index, tmp_path)
    after = stable_sparse_ranking(load_bm25_index(tmp_path), ["unknown"])
    assert before == after == [(0, 0.0), (1, 0.0), (2, 0.0)]


def test_dense_sparse_mapping_mismatch_fails() -> None:
    chunks = [_chunk(0, "d0", "a")]
    sparse = sparse_row_mapping(chunks)
    dense = [
        {
            "faiss_row_id": 0,
            "chunk_id": "wrong",
            "document_id": "d0",
            "chunk_index": 0,
        }
    ]
    with pytest.raises(ValueError, match="differ"):
        validate_dense_sparse_alignment(sparse, dense)


def test_rrf_uses_one_based_chunk_ranks_and_not_raw_scores() -> None:
    dense = [(0, 1000.0), (1, -1000.0)]
    sparse = [(1, 999999.0), (0, -999999.0)]
    fused = reciprocal_rank_fusion(dense, sparse, HYBRID_CONFIG)
    expected = 1 / 61 + 1 / 62
    assert fused[0][1] == pytest.approx(expected)
    assert fused[1][1] == pytest.approx(expected)
    assert [row[0] for row in fused] == [0, 1]
    assert fused[0][2:] == (1, 1000.0, 2, -999999.0)


def test_rrf_fuses_chunks_before_document_collapse() -> None:
    dense = [(0, 1.0), (1, 0.9), (2, 0.8)]
    sparse = [(1, 5.0), (2, 4.0), (0, 3.0)]
    fused = reciprocal_rank_fusion(dense, sparse, HYBRID_CONFIG)
    assert len(fused) == 3
    assert {row[0] for row in fused} == {0, 1, 2}


def test_document_metrics_filters_and_blank_answer() -> None:
    chunks = [_chunk(0, "d0", "a"), _chunk(1, "d1", "b")]
    questions = [
        _question("T", "train", "q", "d0"),
        _question("D1", "dev", "q", "d1", duplicate=True),
        _question("D2", "dev", "q", "d1", answer=""),
    ]
    rankings = [
        [(0, 1.0), (1, 0.0)],
        [(0, 1.0), (1, 0.0)],
        [(1, 1.0), (0, 0.0)],
    ]
    summary, rows = evaluate_rankings(
        rankings=rankings,
        questions=questions,
        chunks=chunks,
        recall_at=(1, 3, 5),
        top_document_ids=2,
    )
    assert summary["full_dev"]["questions"] == 2
    assert summary["decontaminated_dev"]["questions"] == 1
    assert summary["full_dev"]["recall_at_1"] == 0.5
    assert summary["full_dev"]["mrr"] == 0.75
    assert rows[2]["gold_document_rank"] == 1


def test_comparison_calculates_hybrid_deltas() -> None:
    base = {
        "train": {
            "questions": 1,
            "recall_at_1": 0.5,
            "recall_at_3": 0.5,
            "recall_at_5": 0.5,
            "mrr": 0.5,
        }
    }
    hybrid = {
        "train": {
            "questions": 1,
            "recall_at_1": 1.0,
            "recall_at_3": 1.0,
            "recall_at_5": 1.0,
            "mrr": 1.0,
        }
    }
    result = comparison_summary(base, base, hybrid)
    assert result["train"]["hybrid_delta_vs_dense"]["mrr"] == 0.5


def test_build_uses_only_chunk_text_and_question(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config, chunks, questions = _fixture(tmp_path)
    calls: list[list[str]] = []
    original = SparseTokenizer.tokenize_many

    def spy(self: SparseTokenizer, texts: list[str]) -> list[list[str]]:
        calls.append(list(texts))
        return original(self, texts)

    monkeypatch.setattr(SparseTokenizer, "tokenize_many", spy)
    build_sparse_hybrid_baseline(
        config, injected_dense_rankings=_dense_rankings()
    )
    assert calls == [
        [chunk["text"] for chunk in chunks],
        [question["question"] for question in questions],
    ]
    assert all(
        question["answer"] not in calls[1]
        and question["gold_document_id"] not in calls[1]
        for question in questions
    )


def test_input_sha_and_stale_mapping_fail_clearly(tmp_path: Path) -> None:
    config, _, _ = _fixture(tmp_path)
    chunks_path = tmp_path / "chunks.jsonl"
    chunks_path.write_text(chunks_path.read_text() + "\n", encoding="utf-8")
    with pytest.raises(SparseBuildError, match="SHA-256 mismatch"):
        build_sparse_hybrid_baseline(
            config, injected_dense_rankings=_dense_rankings()
        )

    config, _, _ = _fixture(tmp_path / "other")
    build_sparse_hybrid_baseline(
        config, injected_dense_rankings=_dense_rankings()
    )
    mapping_path = tmp_path / "other" / "default-index" / "row_mapping.jsonl"
    mapping_path.write_text("", encoding="utf-8")
    with pytest.raises(SparseBuildError, match="mapping checksum mismatch"):
        load_sparse_retriever(config)


def test_stale_config_fingerprint_and_index_count_fail(
    tmp_path: Path,
) -> None:
    config, chunks, _ = _fixture(tmp_path)
    build_sparse_hybrid_baseline(
        config, injected_dense_rankings=_dense_rankings()
    )
    manifest_path = tmp_path / "default-index" / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["sparse_hybrid_config_fingerprint"] = "stale"
    _write_json(manifest_path, manifest)
    with pytest.raises(SparseBuildError, match="configuration fingerprint"):
        load_sparse_retriever(config)

    index, _ = build_bm25_index([["only"]], BM25_CONFIG)
    index.scores["num_docs"] = 2
    with pytest.raises(ValueError, match="index count"):
        SparseRetriever(
            index=index,
            chunks=chunks[:1],
            mapping=sparse_row_mapping(chunks[:1]),
            tokenizer=SparseTokenizer(TOKENIZER_CONFIG),
        )


def test_two_independent_complete_builds_are_identical(tmp_path: Path) -> None:
    config, _, _ = _fixture(tmp_path)
    first = build_sparse_hybrid_baseline(
        config,
        index_directory=tmp_path / "first-index",
        evaluation_directory=tmp_path / "first-eval",
        injected_dense_rankings=_dense_rankings(),
    )
    second = build_sparse_hybrid_baseline(
        config,
        index_directory=tmp_path / "second-index",
        evaluation_directory=tmp_path / "second-eval",
        injected_dense_rankings=_dense_rankings(),
    )
    assert first["file_sha256"] == second["file_sha256"]
    assert first["manifest"] == second["manifest"]
