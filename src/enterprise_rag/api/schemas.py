from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field


class ErrorBody(BaseModel):
    code: str
    message: str


class ErrorResponse(BaseModel):
    error: ErrorBody


class HealthResponse(BaseModel):
    status: str
    database: str | None = None
    corpus: str | None = None


class AcceptedJobResponse(BaseModel):
    document_id: str
    job_id: str
    status: str = "queued"


class DocumentResponse(BaseModel):
    id: str
    original_filename: str
    media_type: str
    size_bytes: int
    sha256: str
    status: str
    error_message: str | None
    created_at: datetime
    updated_at: datetime


class JobResponse(BaseModel):
    id: str
    document_id: str
    status: str
    stage: str
    attempt_count: int
    error_message: str | None
    created_at: datetime
    updated_at: datetime


class SearchRequest(BaseModel):
    question: str = Field(min_length=1, max_length=10000)
    method: Literal["dense", "bm25", "hybrid", "reranker"] = "dense"
    top_k: int = Field(default=10, ge=1, le=100)


class SearchResult(BaseModel):
    document_id: str
    chunk_id: str
    chunk_index: int
    original_filename: str
    source_file: str
    text: str
    start_char: int
    end_char: int
    score: float
    rank: int


class SearchResponse(BaseModel):
    method: str
    results: list[SearchResult]


class QueryRequest(BaseModel):
    question: str = Field(min_length=1, max_length=10000)


class CitationResponse(BaseModel):
    source_id: str
    document_id: str
    chunk_id: str
    chunk_index: int
    original_filename: str
    source_file: str
    start_char: int
    end_char: int
    text: str


class UsageResponse(BaseModel):
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    total_tokens: int | None = None
    cost: float | None = None


class QueryResponse(BaseModel):
    answer: str
    citations: list[CitationResponse]
    insufficient_context: bool
    usage: UsageResponse


class SystemStatusResponse(BaseModel):
    database: str
    corpus: str
    document_counts: dict[str, int]
    job_counts: dict[str, int]
    active_snapshot: dict[str, int | str | bool] | None
