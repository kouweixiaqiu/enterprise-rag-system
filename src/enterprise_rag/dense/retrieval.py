"""Exact FAISS dense retrieval and stable result ordering."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any, Sequence

import faiss
import numpy as np

from enterprise_rag.dense.encoder import Encoder, validate_embeddings


@dataclass(frozen=True)
class DenseResult:
    rank: int
    score: float
    chunk_id: str
    document_id: str
    chunk_index: int
    text: str
    start_char: int
    end_char: int
    source_file: str


def build_index(vectors: np.ndarray) -> Any:
    if vectors.ndim != 2:
        raise ValueError("vectors must be a two-dimensional array")
    index = faiss.IndexFlatIP(vectors.shape[1])
    index.add(np.ascontiguousarray(vectors, dtype=np.float32))
    return index


def stable_search(index: Any, queries: np.ndarray) -> list[list[tuple[int, float]]]:
    scores, rows = index.search(
        np.ascontiguousarray(queries, dtype=np.float32), index.ntotal
    )
    return [
        sorted(
            ((int(row), float(score)) for row, score in zip(result_rows, result_scores)),
            key=lambda item: (-item[1], item[0]),
        )
        for result_rows, result_scores in zip(rows, scores)
    ]


def row_mapping(chunks: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    return [
        {
            "faiss_row_id": row_id,
            "chunk_id": chunk["chunk_id"],
            "document_id": chunk["document_id"],
            "chunk_index": chunk["chunk_index"],
        }
        for row_id, chunk in enumerate(chunks)
    ]


def validate_row_mapping(
    chunks: Sequence[dict[str, Any]], mapping: Sequence[dict[str, Any]]
) -> None:
    if list(mapping) != row_mapping(chunks):
        raise ValueError("FAISS row mapping does not match chunks.jsonl order")


class DenseRetriever:
    def __init__(
        self,
        *,
        index: Any,
        chunks: Sequence[dict[str, Any]],
        mapping: Sequence[dict[str, Any]],
        encoder: Encoder,
    ) -> None:
        validate_row_mapping(chunks, mapping)
        if index.ntotal != len(chunks):
            raise ValueError("FAISS index count does not match chunk count")
        if index.d != encoder.dimension:
            raise ValueError("FAISS index dimension does not match model dimension")
        self.index, self.chunks, self.encoder = index, list(chunks), encoder

    def retrieve(self, question: str, *, top_k: int) -> list[DenseResult]:
        vectors = validate_embeddings(
            self.encoder.encode_questions([question]),
            count=1,
            dimension=self.encoder.dimension,
        )
        ranked = stable_search(self.index, vectors)[0][:top_k]
        return [
            DenseResult(
                rank=rank,
                score=score,
                chunk_id=self.chunks[row]["chunk_id"],
                document_id=self.chunks[row]["document_id"],
                chunk_index=self.chunks[row]["chunk_index"],
                text=self.chunks[row]["text"],
                start_char=self.chunks[row]["start_char"],
                end_char=self.chunks[row]["end_char"],
                source_file=self.chunks[row]["source_file"],
            )
            for rank, (row, score) in enumerate(ranked, start=1)
        ]


def save_index(path: Path, index: Any) -> None:
    faiss.write_index(index, str(path))


def load_index(path: Path) -> Any:
    return faiss.read_index(str(path))
