"""Build the fixed CUDA cross-encoder reranker baseline."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any, Iterable, Sequence

from enterprise_rag.data.techqa_download import sha256_file
from enterprise_rag.dense.evaluation import (
    collapse_document_ranking,
    question_groups,
    score_document_ranking,
)
from enterprise_rag.rerank.config import (
    DEFAULT_CONFIG,
    RerankerConfig,
    load_reranker_config,
)
from enterprise_rag.rerank.ranking import rerank_hybrid_candidates
from enterprise_rag.rerank.scorer import PairScorer, TransformersPairScorer
from enterprise_rag.sparse.build import (
    _dense_rankings,
    _read_json,
    _validate_dense_artifacts,
    _validate_inputs,
)
from enterprise_rag.sparse.config import load_sparse_hybrid_config
from enterprise_rag.sparse.hybrid import reciprocal_rank_fusion
from enterprise_rag.sparse.retrieval import (
    load_bm25_index,
    sparse_row_mapping,
    stable_sparse_ranking,
)
from enterprise_rag.sparse.tokenizer import SparseTokenizer


class RerankerBuildError(ValueError):
    """Raised when reranker inputs or artifacts violate their contract."""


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


def _nearest(values: Sequence[int], percentile: int) -> int:
    return sorted(values)[max(1, math.ceil(len(values) * percentile / 100)) - 1]


def _stats(values: Sequence[int]) -> dict[str, Any]:
    if not values:
        return {"count": 0}
    return {
        "count": len(values),
        "minimum": min(values),
        "mean": round(sum(values) / len(values), 3),
        "p50": _nearest(values, 50),
        "p90": _nearest(values, 90),
        "p95": _nearest(values, 95),
        "p99": _nearest(values, 99),
        "maximum": max(values),
    }


def _validate_upstream(
    config: RerankerConfig,
) -> tuple[
    list[dict[str, Any]],
    list[dict[str, Any]],
    Any,
    Any,
    dict[str, Any],
    dict[str, Any],
]:
    sparse_config = load_sparse_hybrid_config(
        config.inputs["sparse_hybrid_config"]
    )
    chunks, questions, retrieval_manifest = _validate_inputs(sparse_config)
    if Path(sparse_config.inputs.chunks) != config.inputs["chunks"]:
        raise RerankerBuildError("chunks path differs from Sparse configuration")
    if Path(sparse_config.inputs.questions) != config.inputs["questions"]:
        raise RerankerBuildError("questions path differs from Sparse configuration")
    if len(chunks) != config.validation["expected_chunks"]:
        raise RerankerBuildError("chunk snapshot count mismatch")
    if len(questions) != config.validation["expected_questions"]:
        raise RerankerBuildError("question snapshot count mismatch")
    sparse_manifest = _read_json(config.inputs["sparse_hybrid_manifest"])
    if (
        sparse_manifest.get("sparse_hybrid_config_fingerprint")
        != sparse_config.fingerprint()
    ):
        raise RerankerBuildError("Sparse/Hybrid config fingerprint mismatch")
    if (
        sparse_manifest.get("inputs", {}).get("chunks_sha256")
        != sha256_file(config.inputs["chunks"])
    ):
        raise RerankerBuildError("Sparse/Hybrid chunks SHA mismatch")
    mapping = sparse_row_mapping(chunks)
    dense_index, _, dense_manifest, _ = _validate_dense_artifacts(
        sparse_config, chunks, mapping
    )
    if (
        sha256_file(config.inputs["dense_manifest"])
        != sparse_manifest["inputs"]["dense_manifest_sha256"]
    ):
        raise RerankerBuildError("Dense manifest SHA mismatch")
    bm25_index = load_bm25_index(sparse_config.outputs.index_directory)
    if int(bm25_index.scores["num_docs"]) != len(chunks):
        raise RerankerBuildError("BM25 index count mismatch")
    return (
        chunks,
        questions,
        dense_index,
        bm25_index,
        retrieval_manifest,
        {
            "dense": dense_manifest,
            "sparse": sparse_manifest,
            "sparse_config": sparse_config,
        },
    )


def generate_hybrid_rankings(
    config: RerankerConfig,
    *,
    chunks: Sequence[dict[str, Any]],
    questions: Sequence[dict[str, Any]],
    dense_index: Any,
    bm25_index: Any,
    sparse_config: Any,
) -> list[list[tuple]]:
    tokenizer = SparseTokenizer(sparse_config.tokenizer)
    # Only question crosses either retrieval query boundary.
    question_texts = [question["question"] for question in questions]
    sparse_rankings = [
        stable_sparse_ranking(bm25_index, tokenizer.tokenize(text))
        for text in question_texts
    ]
    dense_rankings = _dense_rankings(sparse_config, questions, dense_index)
    return [
        reciprocal_rank_fusion(dense, sparse, sparse_config.hybrid)
        for dense, sparse in zip(dense_rankings, sparse_rankings)
    ]


def _evaluate(
    *,
    questions: Sequence[dict[str, Any]],
    chunks: Sequence[dict[str, Any]],
    hybrid_rankings: Sequence[Sequence[tuple]],
    complete_rankings: Sequence[Sequence[tuple[int, float]]],
    candidates: Sequence[Sequence[dict[str, Any]]],
    config: RerankerConfig,
) -> tuple[dict[str, Any], list[dict[str, Any]], dict[str, Any]]:
    rows = []
    for question, hybrid, reranked, scored in zip(
        questions, hybrid_rankings, complete_rankings, candidates
    ):
        hybrid_docs = collapse_document_ranking(
            [(item[0], item[1]) for item in hybrid], chunks
        )
        reranked_docs = collapse_document_ranking(reranked, chunks)
        gold = question["gold_document_id"]
        metrics = score_document_ranking(
            gold, reranked_docs, config.evaluation["recall_at"]
        )
        gold_candidates = [
            item for item in scored
            if chunks[item["chunk_row_id"]]["document_id"] == gold
        ]
        hybrid_rank = hybrid_docs.index(gold) + 1
        reranker_rank = metrics["gold_document_rank"]
        rows.append(
            {
                "question_id": question["question_id"],
                "split": question["split"],
                "is_train_duplicate": question["is_train_duplicate"],
                "gold_document_id": gold,
                "candidate_contains_gold_document": bool(gold_candidates),
                "gold_candidate_chunk_count": len(gold_candidates),
                "best_gold_candidate_hybrid_rank": (
                    min(item["hybrid_rank"] for item in gold_candidates)
                    if gold_candidates else None
                ),
                "candidate_unique_document_count": len({
                    chunks[item["chunk_row_id"]]["document_id"] for item in scored
                }),
                "hybrid_gold_document_rank": hybrid_rank,
                "reranker_gold_document_rank": reranker_rank,
                "gold_document_rank_delta": hybrid_rank - reranker_rank,
                **metrics,
                "top_chunk_ids": [
                    chunks[row_id]["chunk_id"]
                    for row_id, _ in reranked[: config.evaluation["top_chunk_ids"]]
                ],
                "top_document_ids": reranked_docs[
                    : config.evaluation["top_document_ids"]
                ],
            }
        )
    by_id = {row["question_id"]: row for row in rows}
    metrics_summary: dict[str, Any] = {}
    coverage: dict[str, Any] = {}
    for name, grouped in question_groups(questions).items():
        selected = [by_id[q["question_id"]] for q in grouped]
        count = len(selected)
        metrics_summary[name] = {
            "questions": count,
            **{
                f"recall_at_{k}": round(
                    sum(row[f"recall_at_{k}"] for row in selected) / count, 8
                )
                for k in config.evaluation["recall_at"]
            },
            "mrr": round(
                sum(row["reciprocal_rank"] for row in selected) / count, 8
            ),
        }
        hits = [row for row in selected if row["candidate_contains_gold_document"]]
        coverage[name] = {
            "questions": count,
            "candidate_gold_hits": len(hits),
            "candidate_gold_coverage": round(len(hits) / count, 8),
            "unique_candidate_documents": _stats(
                [row["candidate_unique_document_count"] for row in selected]
            ),
            "best_gold_candidate_hybrid_rank_when_hit": _stats(
                [row["best_gold_candidate_hybrid_rank"] for row in hits]
            ),
            "gold_candidate_chunk_count": _stats(
                [row["gold_candidate_chunk_count"] for row in selected]
            ),
        }
    return metrics_summary, rows, coverage


def _comparison(
    previous: dict[str, Any],
    reranker: dict[str, Any],
    results: Sequence[dict[str, Any]],
    questions: Sequence[dict[str, Any]],
) -> dict[str, Any]:
    prior = previous["metrics"]
    by_id = {row["question_id"]: row for row in results}
    output = {}
    metric_names = ("recall_at_1", "recall_at_3", "recall_at_5", "mrr")
    for name, grouped in question_groups(questions).items():
        selected = [by_id[q["question_id"]] for q in grouped]
        improved = sum(row["gold_document_rank_delta"] > 0 for row in selected)
        unchanged = sum(row["gold_document_rank_delta"] == 0 for row in selected)
        declined = sum(row["gold_document_rank_delta"] < 0 for row in selected)
        output[name] = {
            "questions": len(selected),
            "dense": prior[name]["dense"],
            "bm25": prior[name]["bm25"],
            "hybrid": prior[name]["hybrid"],
            "reranker": {
                key: reranker[name][key] for key in metric_names
            },
            "reranker_delta_vs_hybrid": {
                key: round(reranker[name][key] - prior[name]["hybrid"][key], 8)
                for key in metric_names
            },
            "gold_document_rank": {
                "improved": improved,
                "unchanged": unchanged,
                "declined": declined,
            },
            "hybrid_miss_top5_reranker_hit_top5": sum(
                row["hybrid_gold_document_rank"] > 5
                and row["reranker_gold_document_rank"] <= 5
                for row in selected
            ),
            "hybrid_hit_top5_reranker_miss_top5": sum(
                row["hybrid_gold_document_rank"] <= 5
                and row["reranker_gold_document_rank"] > 5
                for row in selected
            ),
        }
    return output


def build_reranker_baseline(
    config_path: Path = DEFAULT_CONFIG,
    *,
    output_directory: Path | None = None,
    scorer: PairScorer | None = None,
    injected_hybrid_rankings: Sequence[Sequence[tuple]] | None = None,
) -> dict[str, Any]:
    config = load_reranker_config(config_path)
    chunks, questions, dense_index, bm25_index, retrieval_manifest, upstream = (
        _validate_upstream(config)
    )
    hybrid_rankings = (
        [list(ranking) for ranking in injected_hybrid_rankings]
        if injected_hybrid_rankings is not None
        else generate_hybrid_rankings(
            config,
            chunks=chunks,
            questions=questions,
            dense_index=dense_index,
            bm25_index=bm25_index,
            sparse_config=upstream["sparse_config"],
        )
    )
    if any(len(ranking) < config.inference["candidate_top_k"] for ranking in hybrid_rankings):
        raise RerankerBuildError("formal Hybrid ranking has fewer than 20 candidates")
    scorer = scorer or TransformersPairScorer(
        config, config.outputs["model_cache"]
    )
    complete, online, token_diagnostics = rerank_hybrid_candidates(
        questions=questions,
        chunks=chunks,
        hybrid_rankings=hybrid_rankings,
        scorer=scorer,
        candidate_top_k=config.inference["candidate_top_k"],
    )
    metrics, results, coverage = _evaluate(
        questions=questions,
        chunks=chunks,
        hybrid_rankings=hybrid_rankings,
        complete_rankings=complete,
        candidates=online,
        config=config,
    )
    previous = _read_json(config.inputs["comparison_summary"])
    comparison = _comparison(previous, metrics, results, questions)
    directory = output_directory or config.outputs["directory"]
    directory.mkdir(parents=True, exist_ok=True)
    paths = {
        key: directory / config.outputs[key]
        for key in ("summary", "results", "comparison")
    }
    _write_json(paths["summary"], {
        "schema_version": 1,
        "evaluation_unit": "document_id",
        "metrics": metrics,
        "candidate_coverage": coverage,
    })
    _write_jsonl(paths["results"], results)
    _write_json(paths["comparison"], {"schema_version": 1, "metrics": comparison})
    candidates_per_question = [
        min(config.inference["candidate_top_k"], len(r))
        for r in hybrid_rankings
    ]
    query_lengths = []
    query_raw_lengths = []
    query_truncated_ids = []
    offset = 0
    for question, count in zip(questions, candidates_per_question):
        query_lengths.append(token_diagnostics["query_with_special"][offset])
        query_raw_lengths.append(token_diagnostics["query_raw"][offset])
        if any(
            value > 0
            for value in token_diagnostics["query_deleted"][offset : offset + count]
        ):
            query_truncated_ids.append(question["question_id"])
        offset += count
    pair_lengths = token_diagnostics["pair_untruncated"]
    query_deleted = token_diagnostics["query_deleted"]
    passage_deleted = token_diagnostics["passage_deleted"]
    max_length = config.tokenizer["max_length"]
    query_over_ids = [
        question["question_id"]
        for question, length in zip(questions, query_lengths)
        if length > max_length
    ]
    manifest = {
        "schema_version": 1,
        "inputs": {
            "chunks_sha256": sha256_file(config.inputs["chunks"]),
            "questions_sha256": sha256_file(config.inputs["questions"]),
            "retrieval_config_fingerprint": retrieval_manifest["chunking"]["config_fingerprint"],
            "dense_config_fingerprint": upstream["dense"]["dense_config_fingerprint"],
            "dense_manifest_sha256": sha256_file(config.inputs["dense_manifest"]),
            "sparse_hybrid_config_fingerprint": upstream["sparse"]["sparse_hybrid_config_fingerprint"],
            "sparse_hybrid_manifest_sha256": sha256_file(config.inputs["sparse_hybrid_manifest"]),
        },
        "reranker_config": config.raw,
        "reranker_config_fingerprint": config.fingerprint(),
        "model": {
            **config.model,
            "parameter_count": scorer.model_parameter_count,
        },
        "environment": scorer.environment,
        "input_contract": {
            "query": "retrieval question.question only; no prefix",
            "passage": "candidate chunk.text only; no prefix",
            "excluded": ["answer", "gold_document_id", "metadata", "dense_query_instruction"],
            "original_question_text_modified": False,
            "model_input_token_truncation": (
                "deterministic tokenizer-level longest_first truncation only"
            ),
        },
        "inference": {
            **config.inference,
            **config.tokenizer,
            "candidate_questions": len(questions),
            "candidate_pairs": len(pair_lengths),
        },
        "token_lengths": {
            "query_raw_without_special_tokens": _stats(query_raw_lengths),
            "passage_raw_without_special_tokens": _stats(
                token_diagnostics["passage_raw"]
            ),
            "candidate_pairs_with_special_tokens": {
                **_stats(pair_lengths),
                "over_max_length": sum(x > max_length for x in pair_lengths),
                "over_max_length_ratio": round(
                    sum(x > max_length for x in pair_lengths) / len(pair_lengths), 8
                ),
            },
            "questions_with_special_tokens": {
                **_stats(query_lengths),
                "over_max_length": sum(x > max_length for x in query_lengths),
                "over_max_length_question_ids": query_over_ids,
            },
            "actual_truncation": {
                "query_truncated_candidate_pairs": sum(x > 0 for x in query_deleted),
                "query_truncated_unique_questions": len(query_truncated_ids),
                "query_truncated_question_ids": query_truncated_ids,
                "passage_truncated_candidate_pairs": sum(x > 0 for x in passage_deleted),
                "both_sides_truncated_candidate_pairs": sum(
                    q > 0 and p > 0
                    for q, p in zip(query_deleted, passage_deleted)
                ),
                "query_deleted_tokens": _stats(query_deleted),
                "query_deleted_tokens_when_truncated": _stats(
                    [x for x in query_deleted if x > 0]
                ),
                "passage_deleted_tokens": _stats(passage_deleted),
                "passage_deleted_tokens_when_truncated": _stats(
                    [x for x in passage_deleted if x > 0]
                ),
                "truncated_input_lengths": _stats(
                    token_diagnostics["input_truncated"]
                ),
                "truncated_inputs_over_512": sum(
                    x > max_length
                    for x in token_diagnostics["input_truncated"]
                ),
            },
        },
        "candidate_coverage": coverage,
        "evaluation": metrics,
        "outputs": {
            key: {"filename": config.outputs[key], "sha256": sha256_file(path)}
            for key, path in paths.items()
        },
    }
    manifest_path = directory / config.outputs["manifest"]
    _write_json(manifest_path, manifest)
    hashes = {
        **{key: sha256_file(path) for key, path in paths.items()},
        "manifest": sha256_file(manifest_path),
    }
    return {
        "manifest": manifest,
        "file_sha256": hashes,
        "metrics": metrics,
        "comparison": comparison,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--output-directory", type=Path)
    args = parser.parse_args()
    result = build_reranker_baseline(
        args.config, output_directory=args.output_directory
    )
    print(json.dumps({
        "metrics": result["metrics"],
        "file_sha256": result["file_sha256"],
    }, sort_keys=True))


if __name__ == "__main__":
    main()
