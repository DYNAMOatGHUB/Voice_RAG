"""
app/main.py — FastAPI application.

Endpoints:
  POST /query   — audio file in, JSON QueryResponse out
  GET  /health  — readiness probe (Qdrant + model load status)

All heavy singletons (embedding model, NLI model, Qdrant client, Groq client)
are initialised once in the lifespan context manager, not per-request.
"""
from __future__ import annotations

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware

from app import embedder, generator, guardrails, retriever
from pydantic import BaseModel

from app.models import HealthResponse, QueryResponse
from app import pipeline


class TextQueryRequest(BaseModel):
    """Request body for the text-mode evaluation endpoint."""

    query: str

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# Lifespan — load all singletons at startup
# ─────────────────────────────────────────────────────────────────────────────


@asynccontextmanager
async def lifespan(app: FastAPI):  # noqa: ARG001
    """Initialise all module-level singletons before accepting requests."""
    logger.info("=== Voice RAG startup ===")

    # Embedding model (~1-2 GB, loaded to CPU RAM)
    embedder.load_model()

    # NLI cross-encoder for groundedness gate (~200 MB)
    guardrails.load_nli_model()

    # Qdrant client (just a TCP connection)
    retriever.init_client()

    # Groq client (HTTP client initialisation)
    generator.init_client()

    logger.info("=== All models and clients ready — accepting requests ===")
    yield
    logger.info("=== Voice RAG shutdown ===")


# ─────────────────────────────────────────────────────────────────────────────
# App
# ─────────────────────────────────────────────────────────────────────────────


app = FastAPI(
    title="Voice RAG — Tamil MS MARCO",
    description=(
        "Voice-enabled Retrieval-Augmented Generation over Tamil MS MARCO passages. "
        "HH Goa 2026 Open Trials Task 2."
    ),
    version="0.1.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)


# ─────────────────────────────────────────────────────────────────────────────
# Endpoint: POST /query
# ─────────────────────────────────────────────────────────────────────────────


@app.post(
    "/query",
    response_model=QueryResponse,
    summary="Voice query — audio in, Tamil answer out",
    description=(
        "Upload a WAV audio clip (16 kHz, 16-bit mono recommended). "
        "The pipeline transcribes via Sarvam STT, retrieves Tamil passages "
        "from Qdrant, generates an answer via Groq gpt-oss-20b, and returns "
        "a JSON response with per-stage latency timings."
    ),
)
async def query_endpoint(
    file: UploadFile = File(
        ...,
        description="Audio file (WAV/PCM 16 kHz 16-bit mono). Max 10 MB.",
    ),
) -> QueryResponse:
    # ── Basic validation ───────────────────────────────────────────────────
    max_size_bytes = 10 * 1024 * 1024  # 10 MB
    audio_bytes = await file.read()
    if len(audio_bytes) == 0:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")
    if len(audio_bytes) > max_size_bytes:
        raise HTTPException(
            status_code=413,
            detail=f"File too large ({len(audio_bytes):,} bytes). Max 10 MB.",
        )

    logger.info(
        "Received audio: filename=%s size=%d bytes content_type=%s",
        file.filename,
        len(audio_bytes),
        file.content_type,
    )

    # ── Run the pipeline ───────────────────────────────────────────────────
    result = await pipeline.run(audio_bytes)

    logger.info(
        "Pipeline complete: refused=%s reason=%s timings=%s",
        result.refused,
        result.refusal_reason,
        result.timings.model_dump(),
    )
    return result


# ─────────────────────────────────────────────────────────────────────────────
# Endpoint: GET /health
# ─────────────────────────────────────────────────────────────────────────────


@app.get(
    "/health",
    response_model=HealthResponse,
    summary="Readiness probe",
    description="Check Qdrant connectivity and model load status.",
)
def health_endpoint() -> HealthResponse:
    qdrant_ok = retriever.is_ready()
    models_loaded = embedder.is_loaded() and guardrails.nli_is_loaded()

    collection_point_count: int | None = None
    if qdrant_ok:
        info = retriever.collection_info()
        collection_point_count = info.get("point_count")

    overall_status = "ok" if (qdrant_ok and models_loaded) else "degraded"

    return HealthResponse(
        status=overall_status,
        qdrant_ok=qdrant_ok,
        models_loaded=models_loaded,
        collection_name="tamil_msmarco",
        collection_point_count=collection_point_count,
    )


# ─────────────────────────────────────────────────────────────────────────────
# Endpoint: POST /query/text  (evaluation / dev only — skips STT)
# ─────────────────────────────────────────────────────────────────────────────


@app.post(
    "/query/text",
    response_model=QueryResponse,
    summary="Text-mode query (evaluation / dev only — no STT)",
    description=(
        "Submit a Tamil text query directly, bypassing Sarvam STT. "
        "Runs the full embed → retrieve → guardrails → generate pipeline. "
        "Intended for offline evaluation (eval.py --text-mode) and development."
    ),
)
async def query_text_endpoint(body: TextQueryRequest) -> QueryResponse:
    if not body.query.strip():
        raise HTTPException(status_code=400, detail="query must not be empty.")

    logger.info("Text-mode query: '%s…'", body.query[:60])
    result = await pipeline.run_text(body.query)

    logger.info(
        "Text pipeline complete: refused=%s reason=%s timings=%s",
        result.refused,
        result.refusal_reason,
        result.timings.model_dump(),
    )
    return result

