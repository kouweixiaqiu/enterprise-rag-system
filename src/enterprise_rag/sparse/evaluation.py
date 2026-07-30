"""Evaluation helpers shared by sparse and hybrid rankings."""

from __future__ import annotations

from typing import Any, Sequence

from enterprise_rag.dense.evaluation import (
    collapse_document_ranking,
    question_groups,
    score_document_ranking,
)


def evaluate_rankings(
    *,
    rankings: Sequence[Sequence[tuple[int, float]]],
    questions: Sequence[dict[str, Any]],
    chunks: Sequence[dict[str, Any]],
    recall_at: Sequence[int],
    top_document_ids: int,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    if len(rankings) != len(questions):
        raise ValueError("ranking count does not match question count")
    results: list[dict[str, Any]] = []
    for question, ranking in zip(questions, rankings):
        documents = collapse_document_ranking(
            [(row[0], row[1]) for row in ranking], chunks
        )
        metrics = score_document_ranking(
            question["gold_document_id"], documents, recall_at
        )
        results.append(
            {
                "question_id": question["question_id"],
                "split": question["split"],
                "is_train_duplicate": question["is_train_duplicate"],
                "gold_document_id": question["gold_document_id"],
                **metrics,
                "top_document_ids": documents[:top_document_ids],
            }
        )
    groups = question_groups(questions)
    by_id = {row["question_id"]: row for row in results}
    summary: dict[str, Any] = {}
    for group_name, group_questions in groups.items():
        selected = [by_id[q["question_id"]] for q in group_questions]
        if not selected:
            raise ValueError(f"evaluation group {group_name} is empty")
        count = len(selected)
        summary[group_name] = {
            "questions": count,
            **{
                f"recall_at_{cutoff}": round(
                    sum(row[f"recall_at_{cutoff}"] for row in selected)
                    / count,
                    8,
                )
                for cutoff in recall_at
            },
            "mrr": round(
                sum(row["reciprocal_rank"] for row in selected) / count, 8
            ),
        }
    return summary, results


def comparison_summary(
    dense: dict[str, Any],
    bm25: dict[str, Any],
    hybrid: dict[str, Any],
) -> dict[str, Any]:
    metrics = ("recall_at_1", "recall_at_3", "recall_at_5", "mrr")
    if dense.keys() != bm25.keys() or dense.keys() != hybrid.keys():
        raise ValueError("retrieval summaries have different evaluation groups")
    output: dict[str, Any] = {}
    for group in dense:
        if not (
            dense[group]["questions"]
            == bm25[group]["questions"]
            == hybrid[group]["questions"]
        ):
            raise ValueError("retrieval summaries have different denominators")
        output[group] = {
            "questions": dense[group]["questions"],
            "dense": {key: dense[group][key] for key in metrics},
            "bm25": {key: bm25[group][key] for key in metrics},
            "hybrid": {key: hybrid[group][key] for key in metrics},
            "hybrid_delta_vs_dense": {
                key: round(hybrid[group][key] - dense[group][key], 8)
                for key in metrics
            },
            "hybrid_delta_vs_bm25": {
                key: round(hybrid[group][key] - bm25[group][key], 8)
                for key in metrics
            },
        }
    return output
