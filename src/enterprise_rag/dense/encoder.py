"""Sentence-transformers encoder with the BGE input contract."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Protocol, Sequence

import numpy as np

from enterprise_rag.dense.config import ModelConfig


class Encoder(Protocol):
    dimension: int
    max_seq_length: int

    def encode_passages(self, texts: Sequence[str]) -> np.ndarray: ...
    def encode_questions(self, questions: Sequence[str]) -> np.ndarray: ...
    def token_lengths(
        self, texts: Sequence[str], *, is_query: bool
    ) -> list[int]: ...


def prepare_queries(questions: Sequence[str], instruction: str) -> list[str]:
    """Apply the query instruction exactly once."""
    return [
        question if question.startswith(instruction) else instruction + question
        for question in questions
    ]


def validate_embeddings(
    vectors: np.ndarray, *, count: int, dimension: int
) -> np.ndarray:
    vectors = np.ascontiguousarray(vectors, dtype=np.float32)
    if vectors.shape != (count, dimension):
        raise ValueError(
            f"embedding shape mismatch: {vectors.shape} != {(count, dimension)}"
        )
    if not np.isfinite(vectors).all():
        raise ValueError("embeddings contain non-finite values")
    norms = np.linalg.norm(vectors, axis=1)
    if not np.allclose(norms, 1.0, atol=1e-5):
        raise ValueError("embeddings are not L2-normalized")
    return vectors


@dataclass
class SentenceTransformerEncoder:
    """Pinned, local-snapshot sentence-transformers encoder."""

    config: ModelConfig
    cache_directory: Path

    def __post_init__(self) -> None:
        from huggingface_hub import snapshot_download
        from sentence_transformers import SentenceTransformer

        snapshot = snapshot_download(
            repo_id=self.config.model_id,
            revision=self.config.model_revision,
            cache_dir=str(self.cache_directory),
        )
        self.model = SentenceTransformer(
            snapshot,
            device=self.config.device,
            local_files_only=True,
        )
        self.dimension = int(self.model.get_embedding_dimension())
        self.max_seq_length = int(self.model.max_seq_length)
        if self.dimension != self.config.expected_dimension:
            raise ValueError(
                f"model dimension mismatch: {self.dimension} != "
                f"{self.config.expected_dimension}"
            )
        if self.max_seq_length != self.config.max_seq_length:
            raise ValueError("model max token length does not match configuration")

    def _encode(self, texts: Sequence[str]) -> np.ndarray:
        vectors = self.model.encode(
            list(texts),
            batch_size=self.config.batch_size,
            show_progress_bar=True,
            convert_to_numpy=True,
            normalize_embeddings=True,
        )
        return validate_embeddings(
            vectors, count=len(texts), dimension=self.dimension
        )

    def encode_passages(self, texts: Sequence[str]) -> np.ndarray:
        return self._encode(texts)

    def encode_questions(self, questions: Sequence[str]) -> np.ndarray:
        return self._encode(prepare_queries(questions, self.config.query_instruction))

    def token_lengths(
        self, texts: Sequence[str], *, is_query: bool
    ) -> list[int]:
        inputs = (
            prepare_queries(texts, self.config.query_instruction)
            if is_query
            else list(texts)
        )
        encoded = self.model.tokenizer(
            inputs,
            add_special_tokens=True,
            truncation=False,
            padding=False,
        )
        return [len(ids) for ids in encoded["input_ids"]]
