"""Build BM25 sparse and fixed RRF hybrid retrieval baselines."""

from __future__ import annotations

import argparse
from importlib.metadata import version
import json
import math
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np

from enterprise_rag.data.techqa_download import sha256_file
from enterprise_rag.dense.config import load_dense_config
from enterprise_rag.dense.encoder import (
    SentenceTransformerEncoder,
    validate_embeddings,
)
from enterprise_rag.dense.retrieval import (
    load_index,
    stable_search,
    validate_row_mapping,
)
from enterprise_rag.sparse.config import (
    DEFAULT_CONFIG,
    SparseHybridConfig,
    load_sparse_hybrid_config,
)
from enterprise_rag.sparse.evaluation import (
    comparison_summary,
    evaluate_rankings,
)
from enterprise_rag.sparse.hybrid import reciprocal_rank_fusion
from enterprise_rag.sparse.retrieval import (
    BM25_INDEX_FILES,
    SparseRetriever,
    build_bm25_index,
    load_bm25_index,
    save_bm25_index,
    sparse_row_mapping,
    stable_sparse_ranking,
    validate_dense_sparse_alignment,
    validate_sparse_row_mapping,
)
from enterprise_rag.sparse.tokenizer import SparseTokenizer


class SparseBuildError(ValueError):
    """Raised when sparse/hybrid inputs or artifacts violate their contract."""


def _read_json(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise SparseBuildError(f"cannot read JSON {path}: {exc}") from exc
    if not isinstance(value, dict):
        raise SparseBuildError(f"{path} must contain a JSON object")
    return value


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    try:
        with path.open("r", encoding="utf-8") as stream:
            for line_number, line in enumerate(stream, 1):
                if not line.strip():
                    raise SparseBuildError(f"{path}:{line_number} is blank")
                value = json.loads(line)
                if not isinstance(value, dict):
                    raise SparseBuildError(
                        f"{path}:{line_number} must be a JSON object"
                    )
                records.append(value)
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise SparseBuildError(f"cannot read JSONL {path}: {exc}") from exc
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


def _retrieval_output_hash(manifest: dict[str, Any], kind: str) -> str:
    matches = [
        row
        for row in manifest.get("outputs", [])
        if isinstance(row, dict) and row.get("kind") == kind
    ]
    if len(matches) != 1 or not isinstance(matches[0].get("sha256"), str):
        raise SparseBuildError(f"retrieval manifest lacks {kind} checksum")
    return matches[0]["sha256"]


def _validate_inputs(
    config: SparseHybridConfig,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    retrieval_manifest = _read_json(config.inputs.retrieval_manifest)
    expected = {
        config.inputs.chunks: _retrieval_output_hash(
            retrieval_manifest, "chunks"
        ),
        config.inputs.questions: _retrieval_output_hash(
            retrieval_manifest, "retrieval_questions"
        ),
    }
    for path, expected_sha in expected.items():
        actual = sha256_file(path)
        if actual != expected_sha:
            raise SparseBuildError(
                f"input SHA-256 mismatch for {path}: {actual} != {expected_sha}"
            )
    chunks, questions = (
        _read_jsonl(config.inputs.chunks),
        _read_jsonl(config.inputs.questions),
    )
    if len(chunks) != config.validation.expected_chunks:
        raise SparseBuildError("chunk snapshot count mismatch")
    if len(questions) != config.validation.expected_questions:
        raise SparseBuildError("question snapshot count mismatch")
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
        if not chunk_fields.issubset(chunk) or not isinstance(chunk["text"], str):
            raise SparseBuildError(f"chunks[{index}] violates input schema")
    for index, question in enumerate(questions):
        if (
            not question_fields.issubset(question)
            or not isinstance(question["question"], str)
            or question["split"] not in {"train", "dev"}
        ):
            raise SparseBuildError(f"questions[{index}] violates input schema")
    return chunks, questions, retrieval_manifest


def _validate_dense_artifacts(
    config: SparseHybridConfig,
    chunks: Sequence[dict[str, Any]],
    sparse_mapping: Sequence[dict[str, Any]],
) -> tuple[Any, list[dict[str, Any]], dict[str, Any], dict[str, Any]]:
    dense_config = load_dense_config(config.inputs.dense_config)
    dense_manifest = _read_json(config.inputs.dense_manifest)
    if dense_manifest.get("dense_config_fingerprint") != dense_config.fingerprint():
        raise SparseBuildError("Dense configuration fingerprint mismatch")
    dense_input_sha = (
        dense_manifest.get("inputs", {}).get("chunks", {}).get("sha256")
    )
    if dense_input_sha != sha256_file(config.inputs.chunks):
        raise SparseBuildError("Dense manifest chunks SHA-256 mismatch")
    outputs = dense_manifest.get("outputs", {})
    for name in ("index", "row_mapping", "vectors"):
        path = Path(outputs.get(name, {}).get("path", ""))
        expected = outputs.get(name, {}).get("sha256")
        if not path.is_file() or sha256_file(path) != expected:
            raise SparseBuildError(f"Dense {name} artifact SHA-256 mismatch")
    dense_mapping = _read_jsonl(Path(outputs["row_mapping"]["path"]))
    validate_row_mapping(chunks, dense_mapping)
    validate_dense_sparse_alignment(sparse_mapping, dense_mapping)
    index = load_index(Path(outputs["index"]["path"]))
    if index.ntotal != len(chunks):
        raise SparseBuildError("Dense index count does not match chunk count")
    dense_summary = _read_json(config.inputs.dense_evaluation_summary)
    metrics = dense_summary.get("metrics")
    if not isinstance(metrics, dict):
        raise SparseBuildError("Dense evaluation summary lacks metrics")
    return index, dense_mapping, dense_manifest, metrics


def _nearest(values: list[int], percentile: int) -> int:
    return sorted(values)[max(1, math.ceil(len(values) * percentile / 100)) - 1]


def _length_stats(lengths: list[int]) -> dict[str, Any]:
    if not lengths:
        raise SparseBuildError("cannot summarize empty token lengths")
    return {
        "minimum": min(lengths),
        "maximum": max(lengths),
        "average": round(sum(lengths) / len(lengths), 3),
        "percentiles_nearest_rank": {
            f"p{p}": _nearest(lengths, p) for p in (50, 90, 95, 99)
        },
    }


def _evaluation_payload(metrics: dict[str, Any]) -> dict[str, Any]:
    return {
        "schema_version": 1,
        "evaluation_unit": "document_id",
        "metrics": metrics,
    }


def _rank_queries(
    index: Any, tokenized_questions: Sequence[Sequence[str]]
) -> list[list[tuple[int, float]]]:
    return [
        stable_sparse_ranking(index, tokens)
        for tokens in tokenized_questions
    ]


def _dense_rankings(
    config: SparseHybridConfig,
    questions: Sequence[dict[str, Any]],
    dense_index: Any,
) -> list[list[tuple[int, float]]]:
    dense_config = load_dense_config(config.inputs.dense_config)
    encoder = SentenceTransformerEncoder(
        dense_config.model, dense_config.outputs.model_cache
    )
    # Gold labels, answers, split, and duplicate flags never cross this boundary.
    question_texts = [question["question"] for question in questions]
    vectors = validate_embeddings(
        encoder.encode_questions(question_texts),
        count=len(question_texts),
        dimension=encoder.dimension,
    )
    return stable_search(dense_index, vectors)


def _round_trip_check(
    before: Any,
    after: Any,
    tokenized_questions: Sequence[Sequence[str]],
) -> None:
    if int(after.scores["num_docs"]) != int(before.scores["num_docs"]):
        raise SparseBuildError("BM25 index count changed after reload")
    if after.vocab_dict != before.vocab_dict:
        raise SparseBuildError("BM25 vocabulary changed after reload")
    probes = list(tokenized_questions) + [[]]
    for tokens in probes:
        if stable_sparse_ranking(before, tokens) != stable_sparse_ranking(
            after, tokens
        ):
            raise SparseBuildError("BM25 scores changed after save and reload")


def build_sparse_hybrid_baseline(
    config_path: Path = DEFAULT_CONFIG,
    *,
    index_directory: Path | None = None,
    evaluation_directory: Path | None = None,
    injected_dense_rankings: Sequence[Sequence[tuple[int, float]]] | None = None,
) -> dict[str, Any]:
    config = load_sparse_hybrid_config(config_path)
    chunks, questions, retrieval_manifest = _validate_inputs(config)
    index_directory = index_directory or config.outputs.index_directory
    evaluation_directory = (
        evaluation_directory or config.outputs.evaluation_directory
    )
    index_directory.mkdir(parents=True, exist_ok=True)
    evaluation_directory.mkdir(parents=True, exist_ok=True)

    tokenizer = SparseTokenizer(config.tokenizer)
    # These are the complete sparse input boundaries.
    document_texts = [chunk["text"] for chunk in chunks]
    question_texts = [question["question"] for question in questions]
    tokenized_documents = tokenizer.tokenize_many(document_texts)
    tokenized_questions = tokenizer.tokenize_many(question_texts)
    mapping = sparse_row_mapping(chunks)
    validate_sparse_row_mapping(chunks, mapping)

    dense_index, _, dense_manifest, dense_metrics = _validate_dense_artifacts(
        config, chunks, mapping
    )
    bm25_index, vocabulary = build_bm25_index(
        tokenized_documents, config.bm25
    )
    save_bm25_index(bm25_index, index_directory)
    loaded_bm25 = load_bm25_index(index_directory)
    _round_trip_check(bm25_index, loaded_bm25, tokenized_questions)

    mapping_path = index_directory / config.outputs.row_mapping
    _write_jsonl(mapping_path, mapping)
    sparse_rankings = _rank_queries(loaded_bm25, tokenized_questions)
    if injected_dense_rankings is None:
        dense_rankings = _dense_rankings(config, questions, dense_index)
    else:
        dense_rankings = [list(ranking) for ranking in injected_dense_rankings]
    if len(dense_rankings) != len(questions):
        raise SparseBuildError("Dense ranking count does not match questions")
    hybrid_rankings = [
        reciprocal_rank_fusion(dense, sparse, config.hybrid)
        for dense, sparse in zip(dense_rankings, sparse_rankings)
    ]

    bm25_metrics, bm25_results = evaluate_rankings(
        rankings=sparse_rankings,
        questions=questions,
        chunks=chunks,
        recall_at=config.evaluation.recall_at,
        top_document_ids=config.evaluation.top_document_ids,
    )
    hybrid_metrics, hybrid_results = evaluate_rankings(
        rankings=hybrid_rankings,
        questions=questions,
        chunks=chunks,
        recall_at=config.evaluation.recall_at,
        top_document_ids=config.evaluation.top_document_ids,
    )
    comparison = comparison_summary(
        dense_metrics, bm25_metrics, hybrid_metrics
    )

    output_paths = {
        "bm25_summary": evaluation_directory / config.outputs.bm25_summary,
        "bm25_results": evaluation_directory / config.outputs.bm25_results,
        "hybrid_summary": evaluation_directory / config.outputs.hybrid_summary,
        "hybrid_results": evaluation_directory / config.outputs.hybrid_results,
        "comparison_summary": (
            evaluation_directory / config.outputs.comparison_summary
        ),
    }
    _write_json(output_paths["bm25_summary"], _evaluation_payload(bm25_metrics))
    _write_jsonl(output_paths["bm25_results"], bm25_results)
    _write_json(
        output_paths["hybrid_summary"], _evaluation_payload(hybrid_metrics)
    )
    _write_jsonl(output_paths["hybrid_results"], hybrid_results)
    _write_json(
        output_paths["comparison_summary"],
        {"schema_version": 1, "metrics": comparison},
    )

    document_lengths = [len(tokens) for tokens in tokenized_documents]
    question_lengths = [len(tokens) for tokens in tokenized_questions]
    vocabulary_terms = set(vocabulary) - {""}
    zero_question_ids = [
        question["question_id"]
        for question, tokens in zip(questions, tokenized_questions)
        if not tokens
    ]
    no_in_vocab_ids = [
        question["question_id"]
        for question, tokens in zip(questions, tokenized_questions)
        if tokens and not any(token in vocabulary_terms for token in tokens)
    ]
    index_hashes = {
        filename: sha256_file(index_directory / filename)
        for filename in BM25_INDEX_FILES
    }
    evaluation_hashes = {
        name: sha256_file(path) for name, path in output_paths.items()
    }
    retrieval_fingerprint = retrieval_manifest.get("chunking", {}).get(
        "config_fingerprint"
    )
    if not isinstance(retrieval_fingerprint, str):
        raise SparseBuildError("retrieval config fingerprint is missing")
    manifest = {
        "schema_version": 1,
        "inputs": {
            "chunks_sha256": sha256_file(config.inputs.chunks),
            "questions_sha256": sha256_file(config.inputs.questions),
            "retrieval_manifest_sha256": sha256_file(
                config.inputs.retrieval_manifest
            ),
            "retrieval_config_fingerprint": retrieval_fingerprint,
            "dense_manifest_sha256": sha256_file(config.inputs.dense_manifest),
            "dense_config_fingerprint": dense_manifest[
                "dense_config_fingerprint"
            ],
        },
        "sparse_hybrid_config": config.payload(),
        "sparse_hybrid_config_fingerprint": config.fingerprint(),
        "software": {
            "bm25s": version("bm25s"),
            "numpy": version("numpy"),
            "bm25s_license": config.bm25.license,
        },
        "tokenizer": {
            "version": config.tokenizer.version,
            "unicode_normalization": config.tokenizer.unicode_normalization,
            "lowercase": config.tokenizer.lowercase,
            "regex": config.tokenizer.regex,
            "stemming": False,
            "stopword_removal": False,
        },
        "bm25": {
            "implementation": config.bm25.implementation,
            "method": config.bm25.method,
            "k1": config.bm25.k1,
            "b": config.bm25.b,
            "backend": config.bm25.backend,
            "dtype": "float32",
            "documents": len(chunks),
            "document_vocabulary_size": len(vocabulary_terms),
            "bm25s_vocabulary_size_including_empty_token": len(vocabulary),
        },
        "hybrid": {
            "fusion_unit": "chunk",
            "formula": (
                "dense_weight/(rrf_k+dense_rank) + "
                "sparse_weight/(rrf_k+sparse_rank)"
            ),
            "rank_origin": 1,
            "rrf_k": config.hybrid.rrf_k,
            "dense_weight": config.hybrid.dense_weight,
            "sparse_weight": config.hybrid.sparse_weight,
            "tie_break": "chunks.jsonl row ID ascending",
        },
        "token_statistics": {
            "documents": _length_stats(document_lengths),
            "questions": _length_stats(question_lengths),
            "zero_token_documents": sum(length == 0 for length in document_lengths),
            "zero_token_questions": len(zero_question_ids),
            "zero_token_question_ids": zero_question_ids,
            "questions_without_in_vocabulary_tokens": len(no_in_vocab_ids),
            "questions_without_in_vocabulary_token_ids": no_in_vocab_ids,
        },
        "evaluation": {
            "bm25": bm25_metrics,
            "hybrid": hybrid_metrics,
            "comparison": comparison,
        },
        "outputs": {
            "bm25_index_files": index_hashes,
            "row_mapping": {
                "filename": config.outputs.row_mapping,
                "sha256": sha256_file(mapping_path),
            },
            "evaluation_files": evaluation_hashes,
        },
    }
    manifest_path = index_directory / config.outputs.manifest
    _write_json(manifest_path, manifest)
    file_sha256 = {
        **{f"index/{name}": digest for name, digest in index_hashes.items()},
        "index/row_mapping.jsonl": sha256_file(mapping_path),
        "index/manifest.json": sha256_file(manifest_path),
        **{f"evaluation/{name}": digest for name, digest in evaluation_hashes.items()},
    }
    return {
        "manifest": manifest,
        "file_sha256": file_sha256,
        "bm25_metrics": bm25_metrics,
        "hybrid_metrics": hybrid_metrics,
        "comparison": comparison,
    }


def load_sparse_retriever(
    config_path: Path = DEFAULT_CONFIG,
    *,
    index_directory: Path | None = None,
) -> SparseRetriever:
    config = load_sparse_hybrid_config(config_path)
    chunks, _, _ = _validate_inputs(config)
    directory = index_directory or config.outputs.index_directory
    manifest = _read_json(directory / config.outputs.manifest)
    if manifest.get("sparse_hybrid_config_fingerprint") != config.fingerprint():
        raise SparseBuildError("sparse/hybrid configuration fingerprint mismatch")
    if (
        manifest.get("inputs", {}).get("chunks_sha256")
        != sha256_file(config.inputs.chunks)
    ):
        raise SparseBuildError("chunks SHA-256 mismatch")
    for filename, expected in (
        manifest.get("outputs", {}).get("bm25_index_files", {}).items()
    ):
        if sha256_file(directory / filename) != expected:
            raise SparseBuildError(f"BM25 index file checksum mismatch: {filename}")
    mapping_path = directory / config.outputs.row_mapping
    mapping_expected = (
        manifest.get("outputs", {}).get("row_mapping", {}).get("sha256")
    )
    if sha256_file(mapping_path) != mapping_expected:
        raise SparseBuildError("sparse row mapping checksum mismatch")
    mapping = _read_jsonl(mapping_path)
    index = load_bm25_index(directory)
    return SparseRetriever(
        index=index,
        chunks=chunks,
        mapping=mapping,
        tokenizer=SparseTokenizer(config.tokenizer),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--index-directory", type=Path)
    parser.add_argument("--evaluation-directory", type=Path)
    args = parser.parse_args()
    result = build_sparse_hybrid_baseline(
        args.config,
        index_directory=args.index_directory,
        evaluation_directory=args.evaluation_directory,
    )
    print(
        json.dumps(
            {
                "bm25": result["bm25_metrics"],
                "hybrid": result["hybrid_metrics"],
                "file_sha256": result["file_sha256"],
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
