"""Chunk-level reciprocal rank fusion."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

from enterprise_rag.sparse.config import HybridConfig


@dataclass(frozen=True)
class HybridResult:
    rank: int
    rrf_score: float
    dense_rank: int
    dense_score: float
    sparse_rank: int
    sparse_score: float
    chunk_id: str
    document_id: str
    chunk_index: int
    text: str
    start_char: int
    end_char: int
    source_file: str


def reciprocal_rank_fusion(
    dense_ranking: Sequence[tuple[int, float]],
    sparse_ranking: Sequence[tuple[int, float]],
    config: HybridConfig,
) -> list[tuple[int, float, int, float, int, float]]:
    if len(dense_ranking) != len(sparse_ranking):
        raise ValueError("Dense and sparse rankings must have equal lengths")
    dense = {
        row_id: (rank, score)
        for rank, (row_id, score) in enumerate(dense_ranking, 1)
    }
    sparse = {
        row_id: (rank, score)
        for rank, (row_id, score) in enumerate(sparse_ranking, 1)
    }
    if dense.keys() != sparse.keys() or len(dense) != len(dense_ranking):
        raise ValueError("rankings must contain each chunk exactly once")
    fused = []
    for row_id in dense:
        dense_rank, dense_score = dense[row_id]
        sparse_rank, sparse_score = sparse[row_id]
        rrf_score = (
            config.dense_weight / (config.rrf_k + dense_rank)
            + config.sparse_weight / (config.rrf_k + sparse_rank)
        )
        fused.append(
            (
                row_id,
                rrf_score,
                dense_rank,
                dense_score,
                sparse_rank,
                sparse_score,
            )
        )
    return sorted(fused, key=lambda item: (-item[1], item[0]))


class HybridRetriever:
    def __init__(
        self,
        *,
        chunks: Sequence[dict[str, Any]],
        config: HybridConfig,
    ) -> None:
        self.chunks = list(chunks)
        self.config = config

    def fuse(
        self,
        dense_ranking: Sequence[tuple[int, float]],
        sparse_ranking: Sequence[tuple[int, float]],
        *,
        top_k: int,
    ) -> list[HybridResult]:
        ranked = reciprocal_rank_fusion(
            dense_ranking, sparse_ranking, self.config
        )[:top_k]
        return [
            HybridResult(
                rank=rank,
                rrf_score=rrf_score,
                dense_rank=dense_rank,
                dense_score=dense_score,
                sparse_rank=sparse_rank,
                sparse_score=sparse_score,
                chunk_id=self.chunks[row_id]["chunk_id"],
                document_id=self.chunks[row_id]["document_id"],
                chunk_index=self.chunks[row_id]["chunk_index"],
                text=self.chunks[row_id]["text"],
                start_char=self.chunks[row_id]["start_char"],
                end_char=self.chunks[row_id]["end_char"],
                source_file=self.chunks[row_id]["source_file"],
            )
            for rank, (
                row_id,
                rrf_score,
                dense_rank,
                dense_score,
                sparse_rank,
                sparse_score,
            ) in enumerate(ranked, 1)
        ]
