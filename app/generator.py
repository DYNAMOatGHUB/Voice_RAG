"""
app/generator.py — Groq chat completion wrapper.

Model: openai/gpt-oss-20b
  • 21B MoE (3.6B active params), Apache 2.0, available on Groq LPU.
  • DO NOT use llama-3.1-8b-instant — deprecated as of August 2026.
  • reasoning_effort="low" recommended for sub-200 ms generation TTFT.

The Groq client is initialised once at startup and reused across requests.
"""
from __future__ import annotations

import logging
import time
from typing import Optional

from groq import Groq

from app.config import settings

logger = logging.getLogger(__name__)

MODEL_ID = "openai/gpt-oss-20b"

_client: Optional[Groq] = None


def init_client() -> None:
    """Initialise the Groq client singleton.

    Call once at FastAPI startup. Subsequent calls are no-ops.
    """
    global _client
    if _client is not None:
        return
    if not settings.groq_api_key:
        raise RuntimeError(
            "GROQ_API_KEY is not set. Copy .env.example → .env and fill the key."
        )
    _client = Groq(api_key=settings.groq_api_key)
    logger.info("Groq client initialised (model: %s)", MODEL_ID)


def _require_client() -> Groq:
    if _client is None:
        raise RuntimeError(
            "Groq client not initialised. Call generator.init_client() at startup."
        )
    return _client


_SYSTEM_PROMPT = (
    "நீங்கள் ஒரு தமிழ் மொழி கேள்வி-பதில் உதவியாளர். "  # You are a Tamil Q&A assistant.
    "கொடுக்கப்பட்ட பகுதிகளை மட்டுமே பயன்படுத்தி தமிழில் பதில் கொடுங்கள். "
    # Answer in Tamil using only the provided passages.
    "பகுதிகளில் இல்லாத தகவல்களை சேர்க்காதீர்கள்."
    # Do not add information not present in the passages.
)


def generate_answer(
    query: str,
    passages: list[str],
) -> tuple[str, float]:
    """Generate a Tamil answer for *query* grounded in *passages*.

    Uses streaming mode so time-to-first-token is the dominant latency
    contributor that gets measured; full completion time is also captured.

    Args:
        query: Tamil query text (from STT).
        passages: List of Tamil passage strings (top-K from Qdrant).

    Returns:
        (answer_text, ms_elapsed) — ms_elapsed is wall-clock from API call
        start to last streamed token (TTFT ≈ ms_elapsed for short answers).
    """
    client = _require_client()

    context = "\n\n".join(
        f"பகுதி {i+1}: {p}" for i, p in enumerate(passages)  # "Passage N:"
    )
    user_message = f"கேள்வி: {query}\n\nசூழல்:\n{context}"  # "Question: ... Context: ..."

    t0 = time.perf_counter()
    answer_parts: list[str] = []
    ttft_ms: float | None = None

    with client.chat.completions.create(
        model=MODEL_ID,
        messages=[
            {"role": "system", "content": _SYSTEM_PROMPT},
            {"role": "user", "content": user_message},
        ],
        reasoning_effort=settings.groq_reasoning_effort,
        temperature=0.1,      # low temperature for factual grounding
        max_tokens=512,
        stream=True,
    ) as stream:
        for chunk in stream:
            delta = chunk.choices[0].delta.content or ""
            if delta and ttft_ms is None:
                ttft_ms = (time.perf_counter() - t0) * 1000.0
                logger.debug("TTFT: %.1f ms", ttft_ms)
            answer_parts.append(delta)

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    answer = "".join(answer_parts).strip()
    logger.debug("Generation complete: %.1f ms | %d chars", elapsed_ms, len(answer))
    return answer, elapsed_ms

