"""Document-level dense retrieval evaluation."""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np

from enterprise_rag.dense.retrieval import stable_search


def question_groups(
    questions: Sequence[dict[str, Any]],
) -> dict[str, list[dict[str, Any]]]:
    return {
        "train": [q for q in questions if q["split"] == "train"],
        "full_dev": [q for q in questions if q["split"] == "dev"],
        "decontaminated_dev": [
            q
            for q in questions
            if q["split"] == "dev" and not q["is_train_duplicate"]
        ],
    }


def collapse_document_ranking(
    ranked_rows: Sequence[tuple[int, float]],
    chunks: Sequence[dict[str, Any]],
) -> list[str]:
    seen: set[str] = set()
    documents: list[str] = []
    for row_id, _ in ranked_rows:
        document_id = chunks[row_id]["document_id"]
        if document_id not in seen:
            seen.add(document_id)
            documents.append(document_id)
    return documents


def score_document_ranking(
    gold_document_id: str, documents: Sequence[str], recall_at: Sequence[int]
) -> dict[str, Any]:
    rank = (
        documents.index(gold_document_id) + 1
        if gold_document_id in documents
        else None
    )
    result: dict[str, Any] = {
        "gold_document_rank": rank,
        "reciprocal_rank": 0.0 if rank is None else 1.0 / rank,
    }
    for cutoff in recall_at:
        result[f"recall_at_{cutoff}"] = int(rank is not None and rank <= cutoff)
    return result


def evaluate(
    *,
    index: Any,
    query_vectors: np.ndarray,
    questions: Sequence[dict[str, Any]],
    chunks: Sequence[dict[str, Any]],
    recall_at: Sequence[int],
    top_document_ids: int,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    rankings = stable_search(index, query_vectors)
    results: list[dict[str, Any]] = []
    for question, ranked_rows in zip(questions, rankings):
        documents = collapse_document_ranking(ranked_rows, chunks)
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
    by_id = {record["question_id"]: record for record in results}
    summary: dict[str, Any] = {}
    for name, group in groups.items():
        selected = [by_id[q["question_id"]] for q in group]
        count = len(selected)
        if count == 0:
            raise ValueError(f"evaluation group {name} is empty")
        summary[name] = {
            "questions": count,
            **{
                f"recall_at_{cutoff}": round(
                    sum(row[f"recall_at_{cutoff}"] for row in selected) / count,
                    8,
                )
                for cutoff in recall_at
            },
            "mrr": round(
                sum(row["reciprocal_rank"] for row in selected) / count, 8
            ),
        }
    return summary, results
