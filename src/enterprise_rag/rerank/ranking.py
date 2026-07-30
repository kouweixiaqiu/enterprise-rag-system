"""Candidate selection, raw-logit reranking, and complete ranking assembly."""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np

from enterprise_rag.rerank.scorer import PairScorer


def rerank_hybrid_candidates(
    *,
    questions: Sequence[dict[str, Any]],
    chunks: Sequence[dict[str, Any]],
    hybrid_rankings: Sequence[Sequence[tuple]],
    scorer: PairScorer,
    candidate_top_k: int,
) -> tuple[
    list[list[tuple[int, float]]],
    list[list[dict[str, Any]]],
    dict[str, list[int]],
]:
    if len(questions) != len(hybrid_rankings):
        raise ValueError("question and Hybrid ranking counts differ")
    candidates = [
        list(ranking[: min(candidate_top_k, len(ranking))])
        for ranking in hybrid_rankings
    ]
    queries: list[str] = []
    passages: list[str] = []
    for question, rows in zip(questions, candidates):
        for row in rows:
            queries.append(question["question"])
            passages.append(chunks[row[0]]["text"])
    diagnostics = scorer.tokenization_diagnostics(queries, passages)
    scores = scorer.score_pairs(queries, passages)
    if len(scores) != len(queries):
        raise ValueError("scorer returned wrong number of logits")

    complete_rankings: list[list[tuple[int, float]]] = []
    online_results: list[list[dict[str, Any]]] = []
    offset = 0
    for rows in candidates:
        scored: list[dict[str, Any]] = []
        for hybrid_rank, row in enumerate(rows, 1):
            row_id, rrf, dense_rank, dense_score, sparse_rank, sparse_score = row
            scored.append(
                {
                    "rerank_score": float(scores[offset]),
                    "hybrid_rank": hybrid_rank,
                    "rrf_score": float(rrf),
                    "dense_rank": int(dense_rank),
                    "dense_score": float(dense_score),
                    "sparse_rank": int(sparse_rank),
                    "sparse_score": float(sparse_score),
                    "chunk_row_id": int(row_id),
                }
            )
            offset += 1
        scored.sort(
            key=lambda item: (
                -item["rerank_score"],
                item["hybrid_rank"],
                item["chunk_row_id"],
            )
        )
        candidate_ids = {item["chunk_row_id"] for item in scored}
        full_hybrid = hybrid_rankings[len(complete_rankings)]
        tail = [
            (int(row[0]), float(row[1]))
            for row in full_hybrid[len(rows):]
            if row[0] not in candidate_ids
        ]
        complete = [
            (item["chunk_row_id"], item["rerank_score"]) for item in scored
        ] + tail
        if len(complete) != len(full_hybrid):
            raise ValueError("complete reranker ranking lost or duplicated chunks")
        complete_rankings.append(complete)
        online_results.append(scored)
    return complete_rankings, online_results, diagnostics


def enrich_online_results(
    scored: Sequence[dict[str, Any]],
    chunks: Sequence[dict[str, Any]],
) -> list[dict[str, Any]]:
    output = []
    for rank, item in enumerate(scored, 1):
        chunk = chunks[item["chunk_row_id"]]
        output.append(
            {
                "rank": rank,
                **item,
                "chunk_id": chunk["chunk_id"],
                "document_id": chunk["document_id"],
                "chunk_index": chunk["chunk_index"],
                "text": chunk["text"],
                "start_char": chunk["start_char"],
                "end_char": chunk["end_char"],
                "source_file": chunk["source_file"],
            }
        )
    return output
