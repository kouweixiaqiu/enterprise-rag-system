"""Stable Dense document context selection."""

from __future__ import annotations

from typing import Any, Sequence


def eligible_dev_questions(
    questions: Sequence[dict[str, Any]],
) -> list[dict[str, Any]]:
    return sorted(
        (
            question
            for question in questions
            if question["split"] == "dev"
            and question["eligible_for_generation_evaluation"] is True
        ),
        key=lambda question: question["question_id"],
    )


def select_dense_context(
    ranked_rows: Sequence[tuple[int, float]],
    chunks: Sequence[dict[str, Any]],
    *,
    document_top_k: int = 5,
) -> list[dict[str, Any]]:
    selected: list[dict[str, Any]] = []
    seen: set[str] = set()
    for dense_chunk_rank, (row_id, _) in enumerate(ranked_rows, 1):
        chunk = chunks[row_id]
        document_id = chunk["document_id"]
        if document_id in seen:
            continue
        seen.add(document_id)
        dense_document_rank = len(selected) + 1
        selected.append(
            {
                "source_id": f"S{dense_document_rank}",
                "source_file": chunk["source_file"],
                "document_id": document_id,
                "chunk_id": chunk["chunk_id"],
                "chunk_index": chunk["chunk_index"],
                "text": chunk["text"],
                "dense_chunk_rank": dense_chunk_rank,
                "dense_document_rank": dense_document_rank,
            }
        )
        if len(selected) == document_top_k:
            break
    if not selected:
        raise ValueError("Dense ranking produced no generation context")
    return selected
