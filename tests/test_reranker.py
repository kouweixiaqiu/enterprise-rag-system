from __future__ import annotations

import json

import numpy as np
import pytest

from enterprise_rag.rerank.build import _comparison, _evaluate
from enterprise_rag.rerank.config import load_reranker_config
from enterprise_rag.rerank.ranking import (
    enrich_online_results,
    rerank_hybrid_candidates,
)
from enterprise_rag.rerank.scorer import TransformersPairScorer


def _chunk(row: int, document: str, text: str) -> dict:
    return {
        "chunk_id": f"c{row}",
        "document_id": document,
        "chunk_index": row,
        "text": text,
        "start_char": 0,
        "end_char": len(text),
        "source_file": f"{document}.txt",
    }


def _question(identifier: str, split: str, gold: str, **extra) -> dict:
    return {
        "question_id": identifier,
        "split": split,
        "question": f"query {identifier}",
        "answer": extra.get("answer", "secret answer"),
        "gold_document_id": gold,
        "is_train_duplicate": extra.get("duplicate", False),
        "eligible_for_generation_evaluation": bool(extra.get("answer", "x")),
    }


def _hybrid(rows: list[int]) -> list[tuple]:
    return [
        (row, 0.1 - rank / 1000, rank, 1.0 - rank, rank, 10.0 - rank)
        for rank, row in enumerate(rows, 1)
    ]


class FakeScorer:
    model_parameter_count = 3
    environment = {
        "python": "test", "torch": "test", "transformers": "test",
        "tokenizers": "test", "numpy": np.__version__, "cuda": "test",
        "cudnn": 1, "gpu": "fake",
    }

    def __init__(self, scores: list[float]) -> None:
        self.scores = np.asarray(scores, dtype=np.float32)
        self.calls: list[tuple[list[str], list[str]]] = []

    def tokenization_diagnostics(self, queries, passages):
        pair = [len(q) + len(p) for q, p in zip(queries, passages)]
        return {
            "query_raw": [len(q) for q in queries],
            "passage_raw": [len(p) for p in passages],
            "pair_untruncated": pair,
            "query_with_special": [len(q) + 2 for q in queries],
            "query_deleted": [0 for _ in queries],
            "passage_deleted": [0 for _ in passages],
            "input_truncated": [min(512, value) for value in pair],
        }

    def score_pairs(self, queries, passages):
        self.calls.append((list(queries), list(passages)))
        return self.scores.copy()


class ToyBatch(dict):
    def __init__(self, rows, masks, sequence_ids):
        super().__init__(input_ids=rows, attention_mask=masks)
        self._sequence_ids = sequence_ids

    def sequence_ids(self, index):
        return self._sequence_ids[index]


class ToyPairTokenizer:
    """Whitespace tokenizer exposing the pair boundaries used by diagnostics."""

    truncation_side = "right"

    def __call__(
        self,
        first,
        second=None,
        *,
        add_special_tokens=True,
        truncation=False,
        max_length=None,
        padding=False,
        return_tensors=None,
    ):
        assert return_tensors is None
        rows, masks, boundaries = [], [], []
        for index, text in enumerate(first):
            query = list(range(10, 10 + len(text.split())))
            passage = (
                list(range(1000, 1000 + len(second[index].split())))
                if second is not None else None
            )
            if passage is not None and truncation == "longest_first":
                budget = max_length - 3
                while len(query) + len(passage) > budget:
                    if len(query) > len(passage):
                        query.pop()
                    else:
                        passage.pop()
            if passage is None:
                row = ([1] + query + [2]) if add_special_tokens else query
                sequence = (
                    [None] + [0] * len(query) + [None]
                    if add_special_tokens else [0] * len(query)
                )
            else:
                row = (
                    [1] + query + [2] + passage + [2]
                    if add_special_tokens else query + passage
                )
                sequence = (
                    [None] + [0] * len(query) + [None]
                    + [1] * len(passage) + [None]
                    if add_special_tokens else
                    [0] * len(query) + [1] * len(passage)
                )
            rows.append(row)
            masks.append([1] * len(row))
            boundaries.append(sequence)
        return ToyBatch(rows, masks, boundaries)


def test_fixed_configuration() -> None:
    config = load_reranker_config()
    assert config.model["model_id"] == "BAAI/bge-reranker-base"
    assert config.model["model_revision"] == (
        "75bc78764e5eeb49e6a4a085e65eb2985ce82320"
    )
    assert config.model["license"] == "MIT"
    assert config.model["device"] == "cuda"
    assert config.model["dtype"] == "float32"
    assert config.tokenizer == {
        "max_length": 512,
        "truncation": "longest_first",
        "truncation_side": "right",
        "padding": "longest",
    }
    assert config.inference["candidate_top_k"] == 20
    assert config.inference["sigmoid_normalization"] is False


def test_inputs_are_question_and_chunk_text_only_and_ordered() -> None:
    chunks = [_chunk(0, "d0", "passage zero"), _chunk(1, "d1", "passage one")]
    questions = [_question("T", "train", "d0")]
    scorer = FakeScorer([2.0, 1.0])
    rerank_hybrid_candidates(
        questions=questions,
        chunks=chunks,
        hybrid_rankings=[_hybrid([0, 1])],
        scorer=scorer,
        candidate_top_k=20,
    )
    queries, passages = scorer.calls[0]
    assert queries == ["query T", "query T"]
    assert passages == ["passage zero", "passage one"]
    combined = queries + passages
    assert questions[0]["answer"] not in combined
    assert questions[0]["gold_document_id"] not in combined
    assert all("Represent this sentence" not in text for text in combined)
    assert all(chunks[0]["source_file"] not in text for text in combined)


def test_longest_first_truncation_is_bounded_attributed_and_deterministic() -> None:
    scorer = object.__new__(TransformersPairScorer)
    scorer.config = load_reranker_config()
    scorer.tokenizer = ToyPairTokenizer()
    long_query = " ".join(f"q{i}" for i in range(600))
    long_passage = " ".join(f"p{i}" for i in range(700))
    original_query = long_query
    queries = [long_query, "short"]
    passages = [long_passage, long_passage]

    first = scorer.tokenization_diagnostics(queries, passages)
    second = scorer.tokenization_diagnostics(queries, passages)
    assert first == second
    assert long_query == original_query
    assert max(first["input_truncated"]) <= 512
    assert sum(value > 0 for value in first["query_deleted"]) == 1
    assert sum(value > 0 for value in first["passage_deleted"]) == 2
    assert sum(
        query > 0 and passage > 0
        for query, passage in zip(
            first["query_deleted"], first["passage_deleted"]
        )
    ) == 1

    encoded_first = scorer.tokenizer(
        queries,
        passages,
        max_length=512,
        truncation="longest_first",
        padding="longest",
    )
    encoded_second = scorer.tokenizer(
        queries,
        passages,
        max_length=512,
        truncation="longest_first",
        padding="longest",
    )
    assert encoded_first["input_ids"] == encoded_second["input_ids"]
    assert encoded_first["attention_mask"] == encoded_second["attention_mask"]


def test_long_query_remains_in_evaluation_and_truncation_ids_are_stable() -> None:
    questions = [
        {**_question("LONG", "dev", "d0"), "question": "x " * 600},
        _question("SHORT", "dev", "d1"),
    ]
    scorer = object.__new__(TransformersPairScorer)
    scorer.config = load_reranker_config()
    scorer.tokenizer = ToyPairTokenizer()
    diagnostics = scorer.tokenization_diagnostics(
        [question["question"] for question in questions],
        ["p " * 600, "brief"],
    )
    truncated_ids = [
        question["question_id"]
        for question, deleted in zip(questions, diagnostics["query_deleted"])
        if deleted > 0
    ]
    assert [question["question_id"] for question in questions] == [
        "LONG", "SHORT"
    ]
    assert truncated_ids == ["LONG"]


def test_chunk_candidates_and_small_fixture_are_supported() -> None:
    chunks = [_chunk(0, "same", "a"), _chunk(1, "same", "b")]
    scorer = FakeScorer([1.0, 2.0])
    complete, online, _ = rerank_hybrid_candidates(
        questions=[_question("T", "train", "same")],
        chunks=chunks,
        hybrid_rankings=[_hybrid([0, 1])],
        scorer=scorer,
        candidate_top_k=20,
    )
    assert len(online[0]) == 2
    assert [row[0] for row in complete[0]] == [1, 0]


def test_raw_logits_sort_and_ties_use_hybrid_then_row() -> None:
    chunks = [_chunk(i, f"d{i}", str(i)) for i in range(3)]
    scorer = FakeScorer([-10.0, -10.0, -20.0])
    complete, online, _ = rerank_hybrid_candidates(
        questions=[_question("T", "train", "d0")],
        chunks=chunks,
        hybrid_rankings=[_hybrid([2, 0, 1])],
        scorer=scorer,
        candidate_top_k=3,
    )
    assert [item["chunk_row_id"] for item in online[0]] == [2, 0, 1]
    assert online[0][0]["rerank_score"] == -10.0
    assert [row[0] for row in complete[0]] == [2, 0, 1]


def test_complete_ranking_appends_tail_without_duplicates() -> None:
    chunks = [_chunk(i, f"d{i}", str(i)) for i in range(5)]
    complete, _, _ = rerank_hybrid_candidates(
        questions=[_question("T", "train", "d0")],
        chunks=chunks,
        hybrid_rankings=[_hybrid([0, 1, 2, 3, 4])],
        scorer=FakeScorer([1.0, 2.0]),
        candidate_top_k=2,
    )
    assert [row[0] for row in complete[0]] == [1, 0, 2, 3, 4]
    assert len({row[0] for row in complete[0]}) == 5


def test_enriched_result_has_required_diagnostics() -> None:
    chunks = [_chunk(0, "d", "text")]
    row = {
        "rerank_score": 1.0, "hybrid_rank": 1, "rrf_score": 0.1,
        "dense_rank": 2, "dense_score": 0.2, "sparse_rank": 3,
        "sparse_score": 4.0, "chunk_row_id": 0,
    }
    result = enrich_online_results([row], chunks)[0]
    assert result["rank"] == 1
    assert result["text"] == "text"
    assert result["chunk_row_id"] == 0


def test_evaluation_coverage_filters_blank_and_rank_changes() -> None:
    config = load_reranker_config()
    chunks = [_chunk(0, "d0", "a"), _chunk(1, "d1", "b"), _chunk(2, "d1", "c")]
    questions = [
        _question("T", "train", "d0"),
        _question("D1", "dev", "d1", duplicate=True),
        _question("D2", "dev", "d1", answer=""),
    ]
    hybrid = [_hybrid([1, 0, 2]), _hybrid([0, 1, 2]), _hybrid([0, 1, 2])]
    complete = [[(0, 1), (1, 0), (2, 0)]] * 3
    candidates = [
        [{"chunk_row_id": row[0], "hybrid_rank": rank} for rank, row in enumerate(r, 1)]
        for r in hybrid
    ]
    summary, rows, coverage = _evaluate(
        questions=questions, chunks=chunks, hybrid_rankings=hybrid,
        complete_rankings=complete, candidates=candidates, config=config,
    )
    assert summary["full_dev"]["questions"] == 2
    assert summary["decontaminated_dev"]["questions"] == 1
    assert coverage["train"]["candidate_gold_coverage"] == 1.0
    assert rows[2]["gold_candidate_chunk_count"] == 2


def test_comparison_counts_improved_unchanged_declined_and_top5() -> None:
    questions = [
        _question("T1", "train", "d"), _question("T2", "train", "d"),
        _question("T3", "train", "d"),
    ]
    base_metric = {"recall_at_1": 0.0, "recall_at_3": 0.0, "recall_at_5": 0.0, "mrr": 0.0}
    prior = {"metrics": {"train": {
        "questions": 3, "dense": base_metric, "bm25": base_metric, "hybrid": base_metric,
    }, "full_dev": {"questions": 1, "dense": base_metric, "bm25": base_metric, "hybrid": base_metric},
    "decontaminated_dev": {"questions": 1, "dense": base_metric, "bm25": base_metric, "hybrid": base_metric}}}
    # Add dev questions solely so dynamic groups are non-empty.
    questions += [_question("D", "dev", "d"), _question("DD", "dev", "d", duplicate=True)]
    results = []
    for q, delta, hr, rr in zip(questions, [1, 0, -1, 2, 0], [6, 3, 3, 6, 1], [5, 3, 4, 4, 1]):
        results.append({
            "question_id": q["question_id"], "gold_document_rank_delta": delta,
            "hybrid_gold_document_rank": hr, "reranker_gold_document_rank": rr,
        })
    reranker = {
        "train": {"questions": 3, **base_metric},
        "full_dev": {"questions": 2, **base_metric},
        "decontaminated_dev": {"questions": 1, **base_metric},
    }
    prior["metrics"]["full_dev"]["questions"] = 2
    output = _comparison(prior, reranker, results, questions)
    assert output["train"]["gold_document_rank"] == {
        "improved": 1, "unchanged": 1, "declined": 1
    }
    assert output["train"]["hybrid_miss_top5_reranker_hit_top5"] == 1


def test_same_inputs_are_deterministic() -> None:
    chunks = [_chunk(i, f"d{i}", str(i)) for i in range(3)]
    kwargs = dict(
        questions=[_question("T", "train", "d0")],
        chunks=chunks,
        hybrid_rankings=[_hybrid([0, 1, 2])],
        candidate_top_k=2,
    )
    first = rerank_hybrid_candidates(scorer=FakeScorer([0.1, 0.2]), **kwargs)
    second = rerank_hybrid_candidates(scorer=FakeScorer([0.1, 0.2]), **kwargs)
    assert json.dumps(first, default=lambda x: x) == json.dumps(second, default=lambda x: x)
