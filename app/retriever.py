"""
app/retriever.py — Thin Qdrant client wrapper.

A module-level QdrantClient is initialised once at FastAPI startup.
All retrieval goes through search(), which returns scored payloads
ready for the pipeline state.
"""
from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from typing import Optional

from qdrant_client import QdrantClient
from qdrant_client.http import models as qdrant_models

from app.config import settings

logger = logging.getLogger(__name__)

_client: Optional[QdrantClient] = None


@dataclass
class ScoredPassage:
    """Flattened view of a Qdrant hit."""

    id: int | str
    score: float
    text_tamil: str
    text_english: str
    query_id: str
    is_selected: bool
    source_query: str
    source_answer: str


def init_client() -> None:
    """Initialise the Qdrant client singleton.

    Call once at application startup. Subsequent calls are no-ops.
    """
    global _client
    if _client is not None:
        return
    logger.info("Connecting to Qdrant at %s", settings.qdrant_url)
    _client = QdrantClient(
        url=settings.qdrant_url,
        api_key=settings.qdrant_api_key,
        timeout=10,
    )
    logger.info("Qdrant client ready (collection: %s)", settings.collection_name)


def _require_client() -> QdrantClient:
    if _client is None:
        raise RuntimeError(
            "Qdrant client not initialised. Call retriever.init_client() at startup."
        )
    return _client


def search(
    query_vector: list[float],
    top_k: int | None = None,
) -> tuple[list[ScoredPassage], float]:
    """Cosine similarity search over the Tamil MS MARCO collection.

    Args:
        query_vector: L2-normalised query embedding (dim 1024).
        top_k: Number of results to return (defaults to settings.top_k).

    Returns:
        (results, ms_elapsed) — results sorted descending by score.
    """
    client = _require_client()
    k = top_k if top_k is not None else settings.top_k

    t0 = time.perf_counter()
    hits = client.search(
        collection_name=settings.collection_name,
        query_vector=query_vector,
        limit=k,
        with_payload=True,
        score_threshold=None,  # we apply the relevance gate ourselves
    )
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    results: list[ScoredPassage] = []
    for hit in hits:
        payload = hit.payload or {}
        results.append(
            ScoredPassage(
                id=hit.id,
                score=hit.score,
                text_tamil=payload.get("passage_tamil", ""),
                text_english=payload.get("passage_english", ""),
                query_id=payload.get("query_id", ""),
                is_selected=bool(payload.get("is_selected", False)),
                source_query=payload.get("query", ""),
                source_answer=payload.get("answer", ""),
            )
        )
    return results, elapsed_ms


def collection_info() -> dict:
    """Return point count and status for the Tamil MS MARCO collection."""
    client = _require_client()
    try:
        info = client.get_collection(settings.collection_name)
        return {
            "status": str(info.status),
            "point_count": info.points_count,
            "vector_size": info.config.params.vectors.size,
        }
    except Exception as exc:
        return {"error": str(exc)}


def is_ready() -> bool:
    """Return True if the client is initialised and Qdrant is reachable."""
    if _client is None:
        return False
    try:
        _client.get_collections()
        return True
    except Exception:
        return False
