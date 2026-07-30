"""Deterministic BM25S index construction, persistence, and retrieval."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import bm25s
import numpy as np

from enterprise_rag.sparse.config import BM25Config
from enterprise_rag.sparse.tokenizer import SparseTokenizer


BM25_INDEX_FILES = (
    "data.csc.index.npy",
    "indices.csc.index.npy",
    "indptr.csc.index.npy",
    "vocab.index.json",
    "params.index.json",
)


@dataclass(frozen=True)
class SparseResult:
    rank: int
    score: float
    chunk_id: str
    document_id: str
    chunk_index: int
    text: str
    start_char: int
    end_char: int
    source_file: str


def sparse_row_mapping(
    chunks: Sequence[dict[str, Any]],
) -> list[dict[str, Any]]:
    return [
        {
            "sparse_row_id": row_id,
            "chunk_id": chunk["chunk_id"],
            "document_id": chunk["document_id"],
            "chunk_index": chunk["chunk_index"],
        }
        for row_id, chunk in enumerate(chunks)
    ]


def validate_sparse_row_mapping(
    chunks: Sequence[dict[str, Any]],
    mapping: Sequence[dict[str, Any]],
) -> None:
    if list(mapping) != sparse_row_mapping(chunks):
        raise ValueError("sparse row mapping does not match chunks.jsonl order")


def validate_dense_sparse_alignment(
    sparse_mapping: Sequence[dict[str, Any]],
    dense_mapping: Sequence[dict[str, Any]],
) -> None:
    if len(sparse_mapping) != len(dense_mapping):
        raise ValueError("Dense and sparse row mappings have different lengths")
    for row_id, (sparse_row, dense_row) in enumerate(
        zip(sparse_mapping, dense_mapping)
    ):
        if sparse_row["sparse_row_id"] != row_id:
            raise ValueError("sparse row IDs are not contiguous")
        if dense_row.get("faiss_row_id") != row_id:
            raise ValueError("Dense row IDs are not contiguous")
        for field in ("chunk_id", "document_id", "chunk_index"):
            if sparse_row[field] != dense_row.get(field):
                raise ValueError(
                    f"Dense and sparse row mappings differ at row {row_id}"
                )


def build_bm25_index(
    tokenized_documents: Sequence[Sequence[str]],
    config: BM25Config,
) -> tuple[Any, dict[str, int]]:
    vocabulary_terms = sorted(
        {token for document in tokenized_documents for token in document}
    )
    vocabulary = {token: index for index, token in enumerate(vocabulary_terms)}
    # bm25s uses this internal sentinel to represent out-of-vocabulary queries.
    vocabulary[""] = len(vocabulary)
    token_ids = [
        [vocabulary[token] for token in document]
        for document in tokenized_documents
    ]
    retriever = bm25s.BM25(
        k1=config.k1,
        b=config.b,
        method=config.method,
        backend=config.backend,
        dtype="float32",
        int_dtype="int32",
    )
    retriever.index(
        (token_ids, vocabulary),
        create_empty_token=True,
        show_progress=False,
    )
    if int(retriever.scores["num_docs"]) != len(tokenized_documents):
        raise ValueError("BM25 index count does not match document count")
    return retriever, vocabulary


def save_bm25_index(index: Any, directory: Path) -> None:
    index.save(
        directory,
        corpus=None,
        allow_pickle=False,
        show_progress=False,
    )
    missing = [name for name in BM25_INDEX_FILES if not (directory / name).is_file()]
    if missing:
        raise ValueError(f"bm25s save omitted required files: {missing}")


def load_bm25_index(directory: Path) -> Any:
    missing = [name for name in BM25_INDEX_FILES if not (directory / name).is_file()]
    if missing:
        raise ValueError(f"BM25 index files are missing: {missing}")
    return bm25s.BM25.load(
        directory,
        load_corpus=False,
        mmap=False,
        allow_pickle=False,
        load_vocab=True,
        show_progress=False,
    )


def stable_sparse_ranking(
    index: Any, query_tokens: Sequence[str]
) -> list[tuple[int, float]]:
    token_ids = [
        index.vocab_dict[token]
        for token in query_tokens
        if token in index.vocab_dict and token != ""
    ]
    if token_ids:
        scores = index.get_scores_from_ids(token_ids)
    else:
        scores = np.zeros(int(index.scores["num_docs"]), dtype=np.float32)
    return sorted(
        enumerate(float(score) for score in scores),
        key=lambda item: (-item[1], item[0]),
    )


class SparseRetriever:
    def __init__(
        self,
        *,
        index: Any,
        chunks: Sequence[dict[str, Any]],
        mapping: Sequence[dict[str, Any]],
        tokenizer: SparseTokenizer,
    ) -> None:
        validate_sparse_row_mapping(chunks, mapping)
        if int(index.scores["num_docs"]) != len(chunks):
            raise ValueError("BM25 index count does not match chunk count")
        self.index = index
        self.chunks = list(chunks)
        self.tokenizer = tokenizer

    def rank_all(self, question: str) -> list[tuple[int, float]]:
        return stable_sparse_ranking(
            self.index, self.tokenizer.tokenize(question)
        )

    def retrieve(self, question: str, *, top_k: int) -> list[SparseResult]:
        ranked = self.rank_all(question)[:top_k]
        return [
            SparseResult(
                rank=rank,
                score=score,
                chunk_id=self.chunks[row_id]["chunk_id"],
                document_id=self.chunks[row_id]["document_id"],
                chunk_index=self.chunks[row_id]["chunk_index"],
                text=self.chunks[row_id]["text"],
                start_char=self.chunks[row_id]["start_char"],
                end_char=self.chunks[row_id]["end_char"],
                source_file=self.chunks[row_id]["source_file"],
            )
            for rank, (row_id, score) in enumerate(ranked, 1)
        ]
