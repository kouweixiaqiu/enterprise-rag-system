"""Deterministic paragraph-aware retrieval chunking."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
import re
from typing import Iterable

from enterprise_rag.retrieval.config import ChunkingConfig


_PARAGRAPH_BREAK = re.compile(r"\n[ \t]*\n(?:[ \t]*\n)*")
_SENTENCE_END = re.compile(r"""[.!?]+(?:["')\]]+)?(?=\s|$)""")
_WHITESPACE = re.compile(r"\s+")


class ChunkingError(ValueError):
    """Raised when text cannot satisfy the configured chunk contract."""


@dataclass(frozen=True)
class ChunkRecord:
    chunk_id: str
    document_id: str
    chunk_index: int
    text: str
    start_char: int
    end_char: int
    source_file: str

    def as_dict(self) -> dict:
        return asdict(self)


@dataclass(frozen=True)
class _Boundaries:
    paragraph: tuple[int, ...]
    sentence: tuple[int, ...]
    word: tuple[int, ...]

    @classmethod
    def from_text(cls, text: str) -> "_Boundaries":
        return cls(
            paragraph=tuple(match.end() for match in _PARAGRAPH_BREAK.finditer(text)),
            sentence=tuple(match.end() for match in _SENTENCE_END.finditer(text)),
            word=tuple(match.end() for match in _WHITESPACE.finditer(text)),
        )

    def by_priority(self) -> tuple[tuple[int, ...], ...]:
        return self.paragraph, self.sentence, self.word

    def all(self) -> tuple[int, ...]:
        return tuple(sorted(set(self.paragraph + self.sentence + self.word)))


def _nearest(values: Iterable[int], target: int) -> int:
    return min(values, key=lambda value: (abs(value - target), value))


def _choose_end(
    *,
    start: int,
    text_length: int,
    boundaries: _Boundaries,
    config: ChunkingConfig,
) -> int:
    hard_end = min(start + config.max_chars, text_length)
    if hard_end == text_length:
        return text_length

    desired = start + config.target_chars
    preferred_minimum = start + max(
        1,
        config.target_chars - config.overlap_chars,
    )
    for boundary_type in boundaries.by_priority():
        candidates = [
            value
            for value in boundary_type
            if preferred_minimum <= value <= hard_end
        ]
        if candidates:
            return _nearest(candidates, desired)

    fallback = [
        value for value in boundaries.all() if start < value <= hard_end
    ]
    if fallback:
        return max(fallback)
    raise ChunkingError(
        "cannot split without cutting a word; "
        f"no natural boundary within {config.max_chars} characters at {start}"
    )


def _choose_next_start(
    *,
    current_start: int,
    end: int,
    boundaries: _Boundaries,
    config: ChunkingConfig,
) -> int:
    desired = end - config.overlap_chars
    natural_boundary_tolerance = max(1, config.overlap_chars // 2)
    lower = max(current_start + 1, desired - natural_boundary_tolerance)
    upper = min(end - 1, desired + natural_boundary_tolerance)

    for boundary_type in boundaries.by_priority():
        candidates = [
            value for value in boundary_type if lower <= value <= upper
        ]
        if candidates:
            next_start = _nearest(candidates, desired)
            if next_start > current_start:
                return next_start

    candidates = [
        value
        for value in boundaries.all()
        if current_start < value < end
    ]
    if candidates:
        return _nearest(candidates, desired)
    raise ChunkingError(
        "overlap cannot advance at a natural boundary; "
        f"chunk interval was [{current_start}, {end})"
    )


def _chunk_id(
    *,
    document_id: str,
    chunk_index: int,
    start_char: int,
    end_char: int,
    text: str,
    config_fingerprint: str,
    chunker_version: str,
) -> str:
    payload = {
        "chunker_version": chunker_version,
        "config_fingerprint": config_fingerprint,
        "document_id": document_id,
        "chunk_index": chunk_index,
        "start_char": start_char,
        "end_char": end_char,
        "text_sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
    }
    encoded = json.dumps(
        payload,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return f"chunk-{hashlib.sha256(encoded).hexdigest()}"


def validate_chunks(
    document_text: str,
    chunks: list[ChunkRecord],
    config: ChunkingConfig,
) -> None:
    """Validate exact slicing, coverage, ordering and forward progress."""
    if not document_text:
        if chunks:
            raise ChunkingError("empty documents must not produce chunks")
        return
    if not chunks:
        raise ChunkingError("non-empty document produced no chunks")
    if chunks[0].start_char != 0:
        raise ChunkingError("first chunk must start at character zero")
    if chunks[-1].end_char != len(document_text):
        raise ChunkingError("last chunk must end at document length")

    previous: ChunkRecord | None = None
    for expected_index, chunk in enumerate(chunks):
        if chunk.chunk_index != expected_index:
            raise ChunkingError("chunk_index must be contiguous from zero")
        if not 0 <= chunk.start_char < chunk.end_char <= len(document_text):
            raise ChunkingError("chunk interval is invalid")
        if chunk.end_char - chunk.start_char > config.max_chars:
            raise ChunkingError("chunk exceeds max_chars")
        if not chunk.text:
            raise ChunkingError("empty chunks are forbidden")
        if chunk.text != document_text[chunk.start_char : chunk.end_char]:
            raise ChunkingError("chunk text does not match its document slice")
        if previous is not None:
            if chunk.start_char <= previous.start_char:
                raise ChunkingError("chunk starts must strictly advance")
            if chunk.start_char > previous.end_char:
                raise ChunkingError("document content is not fully covered")
        previous = chunk


def chunk_document(
    *,
    document_id: str,
    text: str,
    source_file: str,
    config: ChunkingConfig,
) -> list[ChunkRecord]:
    """Split one document without altering any source characters."""
    if not document_id.strip():
        raise ChunkingError("document_id must not be blank")
    if not source_file.strip():
        raise ChunkingError("source_file must not be blank")
    if not text:
        raise ChunkingError("document text must not be empty")

    boundaries = _Boundaries.from_text(text)
    config_fingerprint = config.fingerprint()
    chunks: list[ChunkRecord] = []
    start = 0
    while start < len(text):
        end = _choose_end(
            start=start,
            text_length=len(text),
            boundaries=boundaries,
            config=config,
        )
        if end <= start:
            raise ChunkingError("chunking failed to advance its end offset")
        chunk_text = text[start:end]
        index = len(chunks)
        chunks.append(
            ChunkRecord(
                chunk_id=_chunk_id(
                    document_id=document_id,
                    chunk_index=index,
                    start_char=start,
                    end_char=end,
                    text=chunk_text,
                    config_fingerprint=config_fingerprint,
                    chunker_version=config.chunker_version,
                ),
                document_id=document_id,
                chunk_index=index,
                text=chunk_text,
                start_char=start,
                end_char=end,
                source_file=source_file,
            )
        )
        if end == len(text):
            break
        next_start = _choose_next_start(
            current_start=start,
            end=end,
            boundaries=boundaries,
            config=config,
        )
        if next_start <= start:
            raise ChunkingError("overlap failed to move the chunk start forward")
        start = next_start

    validate_chunks(text, chunks, config)
    return chunks
