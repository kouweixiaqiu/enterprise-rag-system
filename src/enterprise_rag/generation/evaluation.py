"""Deterministic text and citation metrics for saved generation responses."""

from __future__ import annotations

from collections import Counter
import json
import re
import string
import unicodedata
from typing import Any, Sequence


INSUFFICIENT_ANSWER = "The answer cannot be determined from the provided sources."
_ARTICLES = {"a", "an", "the"}
_PUNCTUATION = str.maketrans("", "", string.punctuation)


def normalize_answer(text: str) -> list[str]:
    normalized = unicodedata.normalize("NFKC", text).lower()
    normalized = normalized.translate(_PUNCTUATION)
    return [
        token for token in re.sub(r"\s+", " ", normalized).strip().split(" ")
        if token and token not in _ARTICLES
    ]


def exact_match(prediction: str, gold: str) -> float:
    return float(normalize_answer(prediction) == normalize_answer(gold))


def token_f1(prediction: str, gold: str) -> float:
    predicted, expected = normalize_answer(prediction), normalize_answer(gold)
    if not predicted or not expected:
        return float(predicted == expected)
    common = sum((Counter(predicted) & Counter(expected)).values())
    if not common:
        return 0.0
    precision, recall = common / len(predicted), common / len(expected)
    return 2 * precision * recall / (precision + recall)


def rouge_l_f1(prediction: str, gold: str) -> float:
    predicted, expected = normalize_answer(prediction), normalize_answer(gold)
    if not predicted or not expected:
        return float(predicted == expected)
    previous = [0] * (len(expected) + 1)
    for left in predicted:
        current = [0]
        for index, right in enumerate(expected, 1):
            current.append(
                previous[index - 1] + 1
                if left == right else max(previous[index], current[-1])
            )
        previous = current
    lcs = previous[-1]
    precision, recall = lcs / len(predicted), lcs / len(expected)
    return 2 * precision * recall / (precision + recall) if lcs else 0.0


def parse_grounded_response(
    content: Any, sources: Sequence[dict[str, Any]]
) -> dict[str, Any]:
    allowed = {source["source_id"]: source for source in sources}
    try:
        payload = json.loads(content) if isinstance(content, str) else content
        if not isinstance(payload, dict) or set(payload) != {
            "answer", "citations", "insufficient_context"
        }:
            raise ValueError("response object has wrong fields")
        answer, citations = payload["answer"], payload["citations"]
        insufficient = payload["insufficient_context"]
        if (
            not isinstance(answer, str)
            or not isinstance(citations, list)
            or any(not isinstance(item, str) for item in citations)
            or not isinstance(insufficient, bool)
        ):
            raise ValueError("response fields have wrong types")
        invalid = [item for item in citations if item not in allowed]
        valid = []
        for item in citations:
            if item in allowed and item not in valid:
                valid.append(item)
        if len(citations) != len(set(citations)):
            raise ValueError("citations must be unique")
        if not insufficient and not valid and not invalid:
            raise ValueError("normal answer must cite at least one source")
        if insufficient and answer == INSUFFICIENT_ANSWER and valid:
            raise ValueError("fully insufficient answer must not cite sources")
        return {
            "parse_success": not invalid,
            "answer": answer,
            "citations": citations,
            "valid_citations": valid,
            "invalid_citation_count": len(invalid),
            "insufficient_context": insufficient,
            "error": None if not invalid else "invalid citation",
        }
    except (TypeError, ValueError, json.JSONDecodeError) as exc:
        return {
            "parse_success": False,
            "answer": "",
            "citations": [],
            "valid_citations": [],
            "invalid_citation_count": 0,
            "insufficient_context": False,
            "error": f"{type(exc).__name__}: {exc}",
        }


def evaluate_one(
    question: dict[str, Any],
    request: dict[str, Any],
    response: dict[str, Any],
) -> dict[str, Any]:
    sources = request["context_sources"]
    parsed = parse_grounded_response(response.get("content"), sources)
    source_map = {source["source_id"]: source for source in sources}
    resolved = [source_map[item] for item in parsed["valid_citations"]]
    gold = question["gold_document_id"]
    gold_rank = next(
        (
            source["dense_document_rank"] for source in sources
            if source["document_id"] == gold
        ),
        None,
    )
    valid_count = len(resolved)
    gold_cited_count = sum(source["document_id"] == gold for source in resolved)
    answer = parsed["answer"]
    return {
        "question_id": question["question_id"],
        "split": question["split"],
        "is_train_duplicate": question["is_train_duplicate"],
        "question": question["question"],
        "gold_answer": question["answer"],
        "gold_document_id": gold,
        "retrieval_method": "dense",
        "gold_document_in_context": gold_rank is not None,
        "gold_document_context_rank": gold_rank,
        "context_sources": sources,
        "request_sha256": request["request_sha256"],
        "returned_model": response.get("returned_model"),
        "returned_provider": response.get("returned_provider"),
        "answer": answer,
        "citations": parsed["citations"],
        "resolved_sources": resolved,
        "insufficient_context": parsed["insufficient_context"],
        "finish_reason": response.get("finish_reason"),
        "prompt_tokens": response.get("prompt_tokens"),
        "completion_tokens": response.get("completion_tokens"),
        "total_tokens": response.get("total_tokens"),
        "cost": response.get("cost"),
        "exact_match": exact_match(answer, question["answer"]),
        "token_f1": token_f1(answer, question["answer"]),
        "rouge_l_f1": rouge_l_f1(answer, question["answer"]),
        "cited_source_count": valid_count,
        "invalid_citation_count": parsed["invalid_citation_count"],
        "gold_document_cited": gold_cited_count > 0,
        "citation_precision": (
            gold_cited_count / valid_count if valid_count else 0.0
        ),
        "parse_success": parsed["parse_success"],
        "error": response.get("error") or parsed["error"],
    }


def _mean(rows: Sequence[dict[str, Any]], field: str) -> float:
    return round(sum(float(row[field]) for row in rows) / len(rows), 8)


def summarize(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    if not rows:
        raise ValueError("cannot summarize an empty generation set")
    normal = [row for row in rows if not row["insufficient_context"]]
    gold_present = [row for row in rows if row["gold_document_in_context"]]
    gold_missing = [row for row in rows if not row["gold_document_in_context"]]
    return {
        "questions": len(rows),
        "context_gold_coverage": _mean(rows, "gold_document_in_context"),
        "exact_match": _mean(rows, "exact_match"),
        "token_f1": _mean(rows, "token_f1"),
        "rouge_l_f1": _mean(rows, "rouge_l_f1"),
        "citation_presence_rate": (
            round(
                sum(row["cited_source_count"] > 0 for row in normal) / len(normal),
                8,
            )
            if normal else 0.0
        ),
        "invalid_citation_count": sum(row["invalid_citation_count"] for row in rows),
        "gold_document_citation_rate": _mean(rows, "gold_document_cited"),
        "citation_precision": _mean(rows, "citation_precision"),
        "conditional_gold_citation_rate": (
            _mean(gold_present, "gold_document_cited") if gold_present else 0.0
        ),
        "unnecessary_insufficient_rate": (
            _mean(gold_present, "insufficient_context") if gold_present else 0.0
        ),
        "insufficient_when_gold_missing_rate": (
            _mean(gold_missing, "insufficient_context") if gold_missing else 0.0
        ),
        "insufficient_context_count": sum(
            row["insufficient_context"] for row in rows
        ),
        "parse_failure_count": sum(not row["parse_success"] for row in rows),
    }


def bad_case_queue(rows: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    selected = [
        row for row in rows
        if (
            not row["parse_success"]
            or row["invalid_citation_count"] > 0
            or (
                row["gold_document_in_context"]
                and not row["gold_document_cited"]
            )
            or (
                row["gold_document_in_context"]
                and row["insufficient_context"]
            )
            or row["token_f1"] < 0.5
        )
    ]
    return sorted(
        selected,
        key=lambda row: (
            row["parse_success"],
            not (
                row["gold_document_in_context"]
                and not row["gold_document_cited"]
            ),
            row["token_f1"],
            row["question_id"],
        ),
    )
