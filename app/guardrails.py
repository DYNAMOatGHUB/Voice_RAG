"""
app/guardrails.py — Two non-generative guardrails.

IMPORTANT: neither guardrail may make an LLM call.

1. check_relevance() — pure numeric comparison against top Qdrant cosine score.
2. check_groundedness() — NLI cross-encoder (cross-encoder/nli-deberta-v3-base)
   applied to (passage, answer) pairs.  Returns (is_grounded, max_entailment_score).

The NLI model is loaded once at FastAPI startup via load_nli_model() and stored
as a module-level singleton, just like the embedding model.
"""
from __future__ import annotations

import logging
import time
from typing import Optional

from app.config import settings

logger = logging.getLogger(__name__)

# Lazy singleton for the NLI cross-encoder.
_nli_model = None  # type: Optional[any]

# NLI label order for cross-encoder/nli-deberta-v3-base:
# [contradiction=0, entailment=1, neutral=2]
_ENTAILMENT_IDX = 1


def load_nli_model() -> None:
    """Load the NLI cross-encoder model singleton.

    Call once at application startup. Subsequent calls are no-ops.
    Importing sentence_transformers is deferred here so unit tests that mock
    this module don't need the full torch stack.
    """
    global _nli_model
    if _nli_model is not None:
        return
    from sentence_transformers import CrossEncoder  # noqa: PLC0415

    logger.info("Loading NLI model: %s", settings.nli_model)
    t0 = time.perf_counter()
    _nli_model = CrossEncoder(settings.nli_model)
    elapsed = (time.perf_counter() - t0) * 1000
    logger.info("NLI model loaded in %.0f ms", elapsed)


def nli_is_loaded() -> bool:
    return _nli_model is not None


# ─────────────────────────────────────────────────────────────────────────────
# Guardrail 1 — Relevance gate (pre-generation)
# ─────────────────────────────────────────────────────────────────────────────


def check_relevance(
    top_score: float,
    threshold: float | None = None,
) -> bool:
    """Return True if the top retrieval score is above the threshold.

    This is a pure numeric check — no model call involved.

    Args:
        top_score: Cosine similarity of the top Qdrant hit (0.0–1.0).
        threshold: Override settings.relevance_threshold if provided.

    Returns:
        True  → query is relevant enough; proceed to generation.
        False → query should be refused before generation.
    """
    floor = threshold if threshold is not None else settings.relevance_threshold
    return top_score >= floor


# ─────────────────────────────────────────────────────────────────────────────
# Guardrail 2 — Groundedness gate (post-generation)
# ─────────────────────────────────────────────────────────────────────────────


def check_groundedness(
    answer: str,
    passages: list[str],
    threshold: float | None = None,
    top_n_passages: int = 3,
) -> tuple[bool, float]:
    """Check whether *answer* is entailed by any of the retrieved *passages*.

    Uses a cross-encoder NLI model (not a generative LLM).
    For each (passage, answer) pair the model returns logits for
    [contradiction, entailment, neutral].  We take the max entailment
    score across up to *top_n_passages* passages.

    Args:
        answer: The generated answer string.
        passages: List of Tamil (or English) passage strings.
        threshold: Override settings.groundedness_threshold if provided.
        top_n_passages: How many passages to evaluate (default 3; checking
                        all top_k adds latency unnecessarily).

    Returns:
        (is_grounded: bool, max_entailment_score: float)
        is_grounded=True  → answer is supported; proceed to response.
        is_grounded=False → answer should be refused.

    Raises:
        RuntimeError: If load_nli_model() was not called at startup.
    """
    if _nli_model is None:
        raise RuntimeError(
            "NLI model not loaded. Call guardrails.load_nli_model() at startup."
        )
    if not answer or not passages:
        return False, 0.0

    floor = threshold if threshold is not None else settings.groundedness_threshold

    # Limit to top_n_passages to keep latency bounded.
    eval_passages = passages[:top_n_passages]

    # Build (premise=passage, hypothesis=answer) pairs.
    pairs = [(p, answer) for p in eval_passages]

    t0 = time.perf_counter()
    scores = _nli_model.predict(pairs)  # shape: (N, 3)
    elapsed = (time.perf_counter() - t0) * 1000
    logger.debug("NLI inference on %d pair(s) took %.1f ms", len(pairs), elapsed)

    # Softmax is applied internally by CrossEncoder; scores are already probs.
    import numpy as np  # noqa: PLC0415

    entailment_scores = scores[:, _ENTAILMENT_IDX]
    max_entailment = float(np.max(entailment_scores))

    is_grounded = max_entailment >= floor
    return is_grounded, max_entailment
