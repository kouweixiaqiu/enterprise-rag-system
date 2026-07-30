from __future__ import annotations

from typing import Any, Callable

from enterprise_rag.dense.encoder import validate_embeddings
from enterprise_rag.dense.retrieval import stable_search
from enterprise_rag.rerank.config import load_reranker_config
from enterprise_rag.rerank.ranking import enrich_online_results, rerank_hybrid_candidates
from enterprise_rag.rerank.scorer import PairScorer, TransformersPairScorer
from enterprise_rag.runtime.snapshot import (
    EmptyCorpusError,
    RuntimeSnapshot,
    SnapshotManager,
)
from enterprise_rag.sparse.hybrid import reciprocal_rank_fusion
from enterprise_rag.sparse.retrieval import stable_sparse_ranking


class SearchUnavailableError(RuntimeError):
    pass


class RerankerUnavailableError(SearchUnavailableError):
    pass


class SearchService:
    def __init__(
        self,
        snapshot_manager: SnapshotManager,
        *,
        reranker_factory: Callable[[], PairScorer] | None = None,
    ) -> None:
        self.snapshot_manager = snapshot_manager
        self._reranker_factory = reranker_factory or self._default_reranker
        self._reranker: PairScorer | None = None

    def _default_reranker(self) -> PairScorer:
        import torch

        if not torch.cuda.is_available():
            raise RerankerUnavailableError(
                "reranker requires CUDA under the fixed formal configuration"
            )
        config = load_reranker_config(
            self.snapshot_manager.settings.reranker_config
        )
        return TransformersPairScorer(
            config,
            config.outputs["model_cache"],
        )

    @property
    def reranker(self) -> PairScorer:
        if self._reranker is None:
            try:
                self._reranker = self._reranker_factory()
            except RerankerUnavailableError:
                raise
            except Exception as exc:
                raise RerankerUnavailableError(
                    f"reranker is unavailable: {type(exc).__name__}"
                ) from exc
        return self._reranker

    def dense_ranking(
        self, question: str, snapshot: RuntimeSnapshot
    ) -> list[tuple[int, float]]:
        if snapshot.empty or snapshot.dense_index is None:
            raise EmptyCorpusError("runtime corpus is empty")
        vector = validate_embeddings(
            self.snapshot_manager.encoder.encode_questions([question]),
            count=1,
            dimension=self.snapshot_manager.encoder.dimension,
        )
        return stable_search(snapshot.dense_index, vector)[0]

    @staticmethod
    def sparse_ranking(
        question: str, snapshot: RuntimeSnapshot
    ) -> list[tuple[int, float]]:
        if snapshot.empty or snapshot.sparse_index is None:
            raise EmptyCorpusError("runtime corpus is empty")
        return stable_sparse_ranking(
            snapshot.sparse_index,
            snapshot.tokenizer.tokenize(question),
        )

    @staticmethod
    def _result(
        snapshot: RuntimeSnapshot,
        row_id: int,
        *,
        rank: int,
        score: float,
    ) -> dict[str, Any]:
        chunk = snapshot.chunks[row_id]
        return {
            "document_id": chunk["document_id"],
            "chunk_id": chunk["chunk_id"],
            "chunk_index": chunk["chunk_index"],
            "original_filename": chunk["original_filename"],
            "source_file": chunk["source_file"],
            "text": chunk["text"],
            "start_char": chunk["start_char"],
            "end_char": chunk["end_char"],
            "score": float(score),
            "rank": rank,
        }

    def search(
        self,
        question: str,
        *,
        method: str,
        top_k: int,
    ) -> list[dict[str, Any]]:
        if not question.strip():
            raise ValueError("question must not be blank")
        if not 1 <= top_k <= 100:
            raise ValueError("top_k must be between 1 and 100")
        snapshot = self.snapshot_manager.active()
        dense: list[tuple[int, float]] | None = None
        sparse: list[tuple[int, float]] | None = None
        if method in {"dense", "hybrid", "reranker"}:
            dense = self.dense_ranking(question, snapshot)
        if method in {"bm25", "hybrid", "reranker"}:
            sparse = self.sparse_ranking(question, snapshot)
        if method == "dense":
            ranking = dense
        elif method == "bm25":
            ranking = sparse
        elif method in {"hybrid", "reranker"}:
            assert dense is not None and sparse is not None
            fused = reciprocal_rank_fusion(
                dense, sparse, self.snapshot_manager.sparse_config.hybrid
            )
            if method == "hybrid":
                ranking = [(row[0], row[1]) for row in fused]
            else:
                candidate_k = load_reranker_config(
                    self.snapshot_manager.settings.reranker_config
                ).inference["candidate_top_k"]
                _, scored, _ = rerank_hybrid_candidates(
                    questions=[{"question": question}],
                    chunks=snapshot.chunks,
                    hybrid_rankings=[fused],
                    scorer=self.reranker,
                    candidate_top_k=candidate_k,
                )
                enriched = enrich_online_results(scored[0], snapshot.chunks)
                return [
                    {
                        **{
                            key: row[key]
                            for key in (
                                "document_id",
                                "chunk_id",
                                "chunk_index",
                                "text",
                                "start_char",
                                "end_char",
                                "source_file",
                                "rank",
                            )
                        },
                        "original_filename": snapshot.chunks[
                            row["chunk_row_id"]
                        ]["original_filename"],
                        "score": float(row["rerank_score"]),
                    }
                    for row in enriched[:top_k]
                ]
        else:
            raise ValueError("method must be dense, bm25, hybrid, or reranker")
        assert ranking is not None
        return [
            self._result(snapshot, row_id, rank=rank, score=score)
            for rank, (row_id, score) in enumerate(ranking[:top_k], 1)
        ]
