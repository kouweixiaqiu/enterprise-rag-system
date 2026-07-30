from __future__ import annotations

import pytest

from enterprise_rag.retrieval.chunking import (
    ChunkingError,
    chunk_document,
    validate_chunks,
)
from enterprise_rag.retrieval.config import ChunkingConfig


def _config(
    *,
    target: int = 20,
    maximum: int = 30,
    overlap: int = 5,
) -> ChunkingConfig:
    return ChunkingConfig(
        chunker_version="paragraph-v1",
        target_chars=target,
        max_chars=maximum,
        overlap_chars=overlap,
    )


def _chunks(text: str, config: ChunkingConfig):
    return chunk_document(
        document_id="document-1",
        text=text,
        source_file="source.txt",
        config=config,
    )


def test_prefers_paragraph_boundary_and_preserves_exact_slices() -> None:
    text = "one two three\n\nfour five six\n\nseven eight nine"
    config = _config()

    chunks = _chunks(text, config)

    assert chunks[0].end_char == text.index("four")
    assert all(
        chunk.text == text[chunk.start_char : chunk.end_char]
        for chunk in chunks
    )
    assert all(chunk.text for chunk in chunks)
    validate_chunks(text, chunks, config)


def test_long_paragraph_falls_back_to_sentence_boundary() -> None:
    text = (
        "Alpha words end. Beta words continue. "
        "Gamma words finish. Delta words remain."
    )
    config = _config(target=30, maximum=42, overlap=8)

    chunks = _chunks(text, config)

    assert chunks[0].text.endswith("continue.")
    assert chunks[0].end_char < len(text)
    validate_chunks(text, chunks, config)


def test_long_sentence_falls_back_to_word_boundary_without_cutting_words() -> None:
    text = (
        "alpha beta gamma delta epsilon zeta eta theta "
        "iota kappa lambda mu nu xi omicron"
    )
    config = _config(target=25, maximum=32, overlap=6)

    chunks = _chunks(text, config)

    assert len(chunks) > 1
    for chunk in chunks:
        if chunk.end_char < len(text):
            assert text[chunk.end_char - 1].isspace()
        if chunk.start_char > 0:
            assert text[chunk.start_char - 1].isspace()
    validate_chunks(text, chunks, config)


def test_overlap_advances_and_covers_every_character() -> None:
    text = " ".join(f"word{index}" for index in range(80))
    config = _config(target=45, maximum=55, overlap=12)

    chunks = _chunks(text, config)

    assert chunks[0].start_char == 0
    assert chunks[-1].end_char == len(text)
    assert all(
        current.start_char > previous.start_char
        for previous, current in zip(chunks, chunks[1:])
    )
    assert all(
        current.start_char <= previous.end_char
        for previous, current in zip(chunks, chunks[1:])
    )
    validate_chunks(text, chunks, config)


def test_chunk_order_and_ids_are_deterministic() -> None:
    text = "First paragraph.\n\n" + "word " * 40 + "done."
    config = _config(target=40, maximum=52, overlap=9)

    first = _chunks(text, config)
    second = _chunks(text, config)

    assert first == second
    assert [chunk.chunk_index for chunk in first] == list(range(len(first)))
    assert len({chunk.chunk_id for chunk in first}) == len(first)


def test_unsplittable_long_word_fails_clearly() -> None:
    with pytest.raises(ChunkingError, match="without cutting a word"):
        _chunks("x" * 31 + " tail", _config())


@pytest.mark.parametrize(
    ("target", "maximum", "overlap"),
    [
        (0, 10, 1),
        (10, 9, 1),
        (10, 10, 0),
        (10, 10, 10),
    ],
)
def test_invalid_chunk_config_fails(
    target: int,
    maximum: int,
    overlap: int,
) -> None:
    with pytest.raises(ValueError):
        _config(target=target, maximum=maximum, overlap=overlap)
