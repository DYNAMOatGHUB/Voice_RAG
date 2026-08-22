"""
app/config.py — Pydantic settings loaded from .env

All tuneable knobs live here so nothing is hard-coded in business logic.
"""
from __future__ import annotations

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # ── Sarvam AI ──────────────────────────────────────────────────────────────
    sarvam_api_key: str = ""

    # ── Groq ───────────────────────────────────────────────────────────────────
    groq_api_key: str = ""
    # openai/gpt-oss-20b reasoning effort: low | medium | high
    # "low" recommended for sub-200 ms generation latency
    groq_reasoning_effort: str = "low"

    # ── Qdrant ─────────────────────────────────────────────────────────────────
    qdrant_url: str = "http://localhost:6333"
    qdrant_api_key: str | None = None
    collection_name: str = "tamil_msmarco"

    # ── Retrieval ──────────────────────────────────────────────────────────────
    top_k: int = 5

    # ── Guardrail thresholds ───────────────────────────────────────────────────
    # Cosine similarity floor; below this the query is refused before generation
    relevance_threshold: float = 0.45
    # NLI entailment floor; below this the generated answer is refused
    groundedness_threshold: float = 0.50

    # ── Embedding model ────────────────────────────────────────────────────────
    embedding_model: str = "intfloat/multilingual-e5-large"
    embedding_dim: int = 1024  # output dim for multilingual-e5-large

    # ── NLI cross-encoder for groundedness guard ───────────────────────────────
    nli_model: str = "cross-encoder/nli-deberta-v3-base"

    # ── Sarvam WebSocket URL (fully-formed, do not modify stream_type) ─────────
    # stream_type=fast is the single biggest STT latency knob per project brief.
    sarvam_ws_url: str = (
        "wss://api.sarvam.ai/speech-to-text-realtime/ws"
        "?model=saaras:v3-realtime"
        "&stream_type=fast"
        "&language_code=ta-IN"
    )


# Module-level singleton — import this everywhere
settings = Settings()
