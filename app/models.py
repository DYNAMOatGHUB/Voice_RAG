"""
app/models.py — Pydantic request/response schemas for the FastAPI endpoint.
"""
from __future__ import annotations

from pydantic import BaseModel, Field


class PassageResult(BaseModel):
    """A single retrieved passage included in the response."""

    text_tamil: str = Field(..., description="Tamil passage text as indexed")
    text_english: str = Field(..., description="English passage text (original)")
    score: float = Field(..., description="Cosine similarity score from Qdrant")
    is_selected: bool = Field(
        ...,
        description=(
            "Ground-truth relevance flag from the MS MARCO dataset "
            "(is_selected=1 means the passage was annotated as relevant)"
        ),
    )


class Timings(BaseModel):
    """Per-stage latency in milliseconds.

    STT is always measured separately because it depends on network round-trip
    to Sarvam and is outside the 200 ms retrieval-to-output budget.
    """

    ms_stt: float = Field(0.0, description="Sarvam WebSocket STT (network-dependent)")
    ms_embed: float = Field(0.0, description="Query embedding (E5-large on CPU)")
    ms_retrieve: float = Field(0.0, description="Qdrant cosine search")
    ms_generate: float = Field(0.0, description="Groq gpt-oss-20b generation TTFT")
    ms_groundedness: float = Field(0.0, description="NLI groundedness check (CPU)")
    ms_total: float = Field(0.0, description="Wall-clock end-to-end (audio in → JSON out)")


class ResponseMetadata(BaseModel):
    top_score: float = Field(..., description="Top cosine similarity from Qdrant")
    is_grounded: bool | None = Field(
        None,
        description="True if groundedness gate passed; None if refused before generation",
    )
    query_tamil: str = Field(..., description="Transcribed Tamil query text")
    model_used: str = Field("openai/gpt-oss-20b", description="Generation model ID")
    reasoning_effort: str = Field("low", description="Groq reasoning_effort setting used")


class QueryResponse(BaseModel):
    """Top-level response from POST /query."""

    answer: str = Field("", description="Generated answer (empty if refused)")
    passages: list[PassageResult] = Field(
        default_factory=list, description="Retrieved passages (populated even on refusal)"
    )
    timings: Timings = Field(default_factory=Timings)
    metadata: ResponseMetadata
    refused: bool = Field(False, description="True if any guardrail triggered")
    refusal_reason: str | None = Field(
        None,
        description=(
            "Human-readable reason for refusal: "
            "'low_relevance' | 'not_grounded' | 'stt_error'"
        ),
    )


class HealthResponse(BaseModel):
    status: str
    qdrant_ok: bool
    models_loaded: bool
    collection_name: str
    collection_point_count: int | None = None
