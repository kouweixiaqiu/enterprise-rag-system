"""Deterministic project-owned tokenizer for BM25."""

from __future__ import annotations

import re
import unicodedata
from typing import Sequence

from enterprise_rag.sparse.config import TokenizerConfig


class SparseTokenizer:
    def __init__(self, config: TokenizerConfig) -> None:
        self.config = config
        self.pattern = re.compile(config.regex)

    def tokenize(self, text: str) -> list[str]:
        if not isinstance(text, str):
            raise TypeError("tokenizer input must be a string")
        normalized = unicodedata.normalize(
            self.config.unicode_normalization, text
        )
        if self.config.lowercase:
            normalized = normalized.lower()
        return self.pattern.findall(normalized)

    def tokenize_many(self, texts: Sequence[str]) -> list[list[str]]:
        return [self.tokenize(text) for text in texts]
