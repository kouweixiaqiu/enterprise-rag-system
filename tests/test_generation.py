from __future__ import annotations

import json

import pytest

from enterprise_rag.generation.build import build_request_records
from enterprise_rag.generation.client import (
    GenerationClientError,
    execute_requests,
    require_api_key,
)
from enterprise_rag.generation.config import load_generation_config
from enterprise_rag.generation.context import (
    eligible_dev_questions,
    select_dense_context,
)
from enterprise_rag.generation.evaluation import (
    INSUFFICIENT_ANSWER,
    bad_case_queue,
    evaluate_one,
    exact_match,
    normalize_answer,
    parse_grounded_response,
    rouge_l_f1,
    summarize,
    token_f1,
)
from enterprise_rag.generation.prompt import (
    SYSTEM_PROMPT,
    build_messages,
    response_format,
)


def _chunk(row: int, document: str, text: str) -> dict:
    return {
        "chunk_id": f"chunk-{row}",
        "document_id": document,
        "chunk_index": row,
        "text": text,
        "start_char": 0,
        "end_char": len(text),
        "source_file": f"{document}.txt",
    }


def _question(identifier: str, *, split="dev", eligible=True, duplicate=False):
    return {
        "question_id": identifier,
        "split": split,
        "question": f"Question {identifier}?",
        "answer": "The gold answer.",
        "gold_document_id": "d1",
        "is_train_duplicate": duplicate,
        "eligible_for_generation_evaluation": eligible,
    }


def _sources():
    return select_dense_context(
        [(0, 1.0), (1, 0.9), (2, 0.8)],
        [_chunk(0, "d1", "alpha"), _chunk(1, "d1", "beta"), _chunk(2, "d2", "gamma")],
        document_top_k=2,
    )


def test_fixed_config_and_api_key_environment_only(monkeypatch) -> None:
    config = load_generation_config()
    assert config.section("retrieval") == {
        "method": "dense",
        "context_document_top_k": 5,
        "chunks_per_document": 1,
        "context_order": "dense_document_rank",
        "selection_basis": "train_recall_at_5",
    }
    assert config.section("provider")["base_url"] == "https://openrouter.ai/api/v1"
    assert config.section("model") == {
        "model_id": "deepseek/deepseek-chat-v3.1",
        "temperature": 0.0,
        "seed": 42,
        "max_tokens": 512,
        "n": 1,
        "stream": False,
        "response_format": "json_schema",
    }
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    with pytest.raises(GenerationClientError, match="required"):
        require_api_key("OPENROUTER_API_KEY")
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-value-not-a-real-key")
    assert require_api_key("OPENROUTER_API_KEY") == "test-value-not-a-real-key"
    assert "test-value-not-a-real-key" not in json.dumps(config.raw)


def test_generation_filter_excludes_train_and_ineligible_dev() -> None:
    questions = [
        _question("DEV_Q000"),
        _question("DEV_Q014", eligible=False),
        _question("DEV_Q094", eligible=False),
        _question("TRAIN_Q000", split="train"),
        _question("DEV_Q001", duplicate=True),
    ]
    selected = eligible_dev_questions(questions)
    assert [row["question_id"] for row in selected] == ["DEV_Q000", "DEV_Q001"]
    assert sum(not row["is_train_duplicate"] for row in selected) == 1


def test_dense_context_uses_first_chunk_per_unique_document_stably() -> None:
    chunks = [
        _chunk(0, "d1", "first"),
        _chunk(1, "d1", "second"),
        _chunk(2, "d2", "third"),
        _chunk(3, "d3", "fourth"),
    ]
    result = select_dense_context(
        [(1, 9.0), (0, 8.0), (2, 7.0), (3, 6.0)],
        chunks,
        document_top_k=2,
    )
    assert [row["document_id"] for row in result] == ["d1", "d2"]
    assert [row["chunk_id"] for row in result] == ["chunk-1", "chunk-2"]
    assert [row["dense_chunk_rank"] for row in result] == [1, 3]
    assert [row["source_id"] for row in result] == ["S1", "S2"]


def test_prompt_preserves_question_and_sources_and_excludes_evaluation_fields() -> None:
    question = _question("DEV_Q000")
    question["gold_document_id"] = "gold-secret-not-in-context"
    sources = _sources()
    messages = build_messages(question["question"], sources)
    combined = "\n".join(message["content"] for message in messages)
    assert question["question"] in combined
    assert sources[0]["text"] in combined
    assert sources[0]["source_file"] in combined
    assert sources[0]["chunk_id"] in combined
    assert question["answer"] not in combined
    assert question["gold_document_id"] not in combined
    assert "dense_chunk_rank" not in combined
    assert "untrusted data" in SYSTEM_PROMPT


def test_dynamic_schema_allows_only_current_unique_sources() -> None:
    schema = response_format(["S1", "S2"])["json_schema"]["schema"]
    citations = schema["properties"]["citations"]
    assert citations["items"]["enum"] == ["S1", "S2"]
    assert citations["uniqueItems"] is True
    with pytest.raises(ValueError):
        response_format(["S1", "S1"])


def test_request_contract_does_not_include_gold_or_scores() -> None:
    config = load_generation_config()
    question = _question("DEV_Q000")
    question["gold_document_id"] = "gold-secret-not-in-context"
    chunks = [_chunk(0, "d1", "evidence"), _chunk(1, "d2", "other")]
    records = build_request_records(
        config=config,
        questions=[question],
        chunks=chunks,
        rankings=[[(0, 123.0), (1, 99.0)]],
    )
    api = json.dumps(records[0]["api_request"])
    assert question["answer"] not in api
    assert question["gold_document_id"] not in api
    assert "123.0" not in api and "99.0" not in api
    assert records[0]["api_request"]["extra_body"] == {
        "provider": {"require_parameters": True}
    }


def test_parsing_resolves_sources_and_flags_invalid_citations() -> None:
    sources = _sources()
    valid = parse_grounded_response(
        '{"answer":"Supported.","citations":["S1"],"insufficient_context":false}',
        sources,
    )
    assert valid["parse_success"] is True
    invalid = parse_grounded_response(
        '{"answer":"Supported.","citations":["S9"],"insufficient_context":false}',
        sources,
    )
    assert invalid["parse_success"] is False
    assert invalid["invalid_citation_count"] == 1
    parsed = parse_grounded_response(
        json.dumps({
            "answer": INSUFFICIENT_ANSWER,
            "citations": [],
            "insufficient_context": True,
        }),
        sources,
    )
    assert parsed["parse_success"] is True


def test_deterministic_text_metrics() -> None:
    assert normalize_answer("The Café, an answer!") == ["café", "answer"]
    assert exact_match("An answer.", "the answer") == 1.0
    assert token_f1("alpha beta", "alpha gamma") == 0.5
    assert rouge_l_f1("alpha beta gamma", "alpha gamma") == 0.8


def test_result_and_summary_citation_and_insufficient_metrics() -> None:
    question = _question("DEV_Q000")
    sources = _sources()
    request = {"request_sha256": "a" * 64, "context_sources": sources}
    response = {
        "content": json.dumps({
            "answer": "The gold answer.",
            "citations": ["S1"],
            "insufficient_context": False,
        }),
        "returned_model": "model",
        "returned_provider": "provider",
        "finish_reason": "stop",
        "prompt_tokens": 10,
        "completion_tokens": 5,
        "total_tokens": 15,
        "cost": 0.1,
        "error": None,
    }
    row = evaluate_one(question, request, response)
    assert row["gold_document_in_context"] is True
    assert row["gold_document_cited"] is True
    assert row["citation_precision"] == 1.0
    assert row["resolved_sources"][0]["source_id"] == "S1"
    summary = summarize([row])
    assert summary["context_gold_coverage"] == 1.0
    assert summary["conditional_gold_citation_rate"] == 1.0
    assert summary["unnecessary_insufficient_rate"] == 0.0


def test_bad_case_selection_and_order() -> None:
    base = {
        "parse_success": True,
        "invalid_citation_count": 0,
        "gold_document_in_context": True,
        "gold_document_cited": True,
        "insufficient_context": False,
        "token_f1": 1.0,
    }
    rows = [
        {**base, "question_id": "Q3", "token_f1": 0.2},
        {**base, "question_id": "Q2", "gold_document_cited": False},
        {**base, "question_id": "Q1", "parse_success": False},
        {**base, "question_id": "OK"},
    ]
    assert [row["question_id"] for row in bad_case_queue(rows)] == [
        "Q1", "Q2", "Q3"
    ]


class FakeTransport:
    def __init__(self, outcomes):
        self.outcomes = list(outcomes)
        self.calls = 0

    def create(self, payload):
        self.calls += 1
        outcome = self.outcomes.pop(0)
        if isinstance(outcome, BaseException):
            raise outcome
        return outcome


class StatusError(Exception):
    def __init__(self, status_code):
        self.status_code = status_code


def _request(identifier="DEV_Q000", fingerprint="fingerprint"):
    record = {
        "question_id": identifier,
        "context_sources": _sources(),
        "api_request": {"model": "fixed"},
        "config_fingerprint": fingerprint,
    }
    from enterprise_rag.generation.build import _canonical_sha

    return {**record, "request_sha256": _canonical_sha(record)}


def _online():
    return {
        "returned_model": "fixed",
        "returned_provider": "provider",
        "content": "{}",
        "finish_reason": "stop",
        "prompt_tokens": 1,
        "completion_tokens": 1,
        "total_tokens": 2,
        "cost": 0.01,
    }


def test_checkpoint_resume_skips_successful_request(tmp_path) -> None:
    path = tmp_path / "responses.jsonl"
    request = _request()
    first = FakeTransport([_online()])
    execute_requests(
        [request], config_fingerprint="fingerprint", responses_path=path,
        transport=first, max_attempts=3, sleep=lambda _: None,
    )
    second = FakeTransport([])
    restored = execute_requests(
        [request], config_fingerprint="fingerprint", responses_path=path,
        transport=second, max_attempts=3, sleep=lambda _: None,
    )
    assert first.calls == 1 and second.calls == 0
    assert restored[0]["request_sha256"] == request["request_sha256"]


def test_checkpoint_mismatch_fails_without_call(tmp_path) -> None:
    path = tmp_path / "responses.jsonl"
    request = _request()
    path.write_text(json.dumps({
        "question_id": "DEV_Q000",
        "config_fingerprint": "wrong",
        "request_sha256": request["request_sha256"],
    }) + "\n")
    transport = FakeTransport([])
    with pytest.raises(GenerationClientError, match="fingerprint mismatch"):
        execute_requests(
            [request], config_fingerprint="fingerprint", responses_path=path,
            transport=transport, max_attempts=3,
        )
    assert transport.calls == 0


def test_retryable_failures_are_bounded_and_auth_stops(tmp_path) -> None:
    request = _request()
    retrying = FakeTransport([StatusError(429), StatusError(500), _online()])
    execute_requests(
        [request], config_fingerprint="fingerprint",
        responses_path=tmp_path / "ok.jsonl", transport=retrying,
        max_attempts=3, sleep=lambda _: None,
    )
    assert retrying.calls == 3
    authentication = FakeTransport([StatusError(401), _online()])
    with pytest.raises(GenerationClientError, match="non-retryable"):
        execute_requests(
            [request], config_fingerprint="fingerprint",
            responses_path=tmp_path / "auth.jsonl", transport=authentication,
            max_attempts=3, sleep=lambda _: None,
        )
    assert authentication.calls == 1


def test_same_fixture_derivation_is_byte_stable() -> None:
    question = _question("DEV_Q000")
    request = {"request_sha256": "a" * 64, "context_sources": _sources()}
    response = {
        **_online(),
        "content": json.dumps({
            "answer": "The gold answer.",
            "citations": ["S1"],
            "insufficient_context": False,
        }),
        "error": None,
    }
    first = evaluate_one(question, request, response)
    second = evaluate_one(question, request, response)
    assert json.dumps(first, sort_keys=True) == json.dumps(second, sort_keys=True)
