"""
app/embedder.py — Singleton wrapper around intfloat/multilingual-e5-large.

Usage convention (from the E5 paper):
  • Query text  → prepend "query: "
  • Passage text → prepend "passage: "

The model is loaded once at FastAPI startup via the lifespan context and
stored here as a module-level singleton. Subsequent calls to encode_query()
or encode_passages() are synchronous CPU operations.

Embedding dimension: 1024 (multilingual-e5-large).
Max token length: 512 tokens — passages longer than this are silently truncated
by SentenceTransformer's internal truncation.
"""
from __future__ import annotations

import logging
import time
from typing import Optional

import numpy as np
from sentence_transformers import SentenceTransformer

from app.config import settings

logger = logging.getLogger(__name__)

# Module-level singleton — populated during FastAPI lifespan startup.
_model: Optional[SentenceTransformer] = None


def load_model() -> None:
    """Load the E5-large model into the module singleton.

    Call once at application startup. Subsequent calls are no-ops.
    """
    global _model
    if _model is not None:
        return
    logger.info("Loading embedding model: %s", settings.embedding_model)
    t0 = time.perf_counter()
    _model = SentenceTransformer(settings.embedding_model)
    elapsed = (time.perf_counter() - t0) * 1000
    logger.info("Embedding model loaded in %.0f ms", elapsed)


def _require_model() -> SentenceTransformer:
    if _model is None:
        raise RuntimeError(
            "Embedding model not loaded. Call embedder.load_model() at startup."
        )
    return _model


def encode_query(query: str) -> tuple[list[float], float]:
    """Encode a single query string with the E5 'query: ' prefix.

    Returns:
        (vector, ms_elapsed)
    """
    model = _require_model()
    prefixed = f"query: {query}"
    t0 = time.perf_counter()
    vec = model.encode(
        prefixed,
        normalize_embeddings=True,
        show_progress_bar=False,
    )
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return vec.tolist(), elapsed_ms


def encode_passages(passages: list[str], batch_size: int = 64) -> np.ndarray:
    """Encode a list of passage strings with the E5 'passage: ' prefix.

    Used by ingest.py only (not in the hot path).

    Returns:
        np.ndarray of shape (N, 1024), float32, L2-normalised.
    """
    model = _require_model()
    prefixed = [f"passage: {p}" for p in passages]
    return model.encode(
        prefixed,
        batch_size=batch_size,
        normalize_embeddings=True,
        show_progress_bar=True,
    )


def is_loaded() -> bool:
    """Return True if the model singleton has been initialised."""
    return _model is not None
