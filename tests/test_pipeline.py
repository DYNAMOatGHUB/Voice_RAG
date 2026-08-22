"""
tests/test_pipeline.py — Integration smoke tests for the FastAPI endpoints.

Uses httpx AsyncClient with mocked downstream dependencies so:
  - No Qdrant Docker required
  - No Sarvam API key required
  - No Groq API key required
  - No model weights downloaded

We mock at the module boundary:
  - app.stt.transcribe_audio_with_retry
  - app.embedder.encode_query
  - app.retriever.search
  - app.retriever.is_ready / collection_info
  - app.generator.generate_answer
  - app.guardrails._nli_model (for groundedness gate)
  - app.embedder._model (to fake is_loaded())
"""
from __future__ import annotations

import asyncio
from unittest.mock import AsyncMock, MagicMock, patch

import numpy as np
import pytest
import pytest_asyncio
from httpx import ASGITransport, AsyncClient

from app.retriever import ScoredPassage

# ─────────────────────────────────────────────────────────────────────────────
# Fixtures
# ─────────────────────────────────────────────────────────────────────────────

FAKE_TRANSCRIPT = "தமிழ் நாட்டின் தலைநகரம் எது?"  # "What is the capital of Tamil Nadu?"
FAKE_VECTOR = [0.01] * 1024
FAKE_PASSAGES = [
    ScoredPassage(
        id=1,
        score=0.88,
        text_tamil="சென்னை தமிழ் நாட்டின் தலைநகரமாகும்.",  # Chennai is the capital of Tamil Nadu.
        text_english="Chennai is the capital of Tamil Nadu.",
        query_id="q001",
        is_selected=True,
        source_query=FAKE_TRANSCRIPT,
        source_answer="Chennai",
    ),
    ScoredPassage(
        id=2,
        score=0.72,
        text_tamil="தமிழ் நாடு தென்னிந்தியாவில் உள்ளது.",  # Tamil Nadu is in South India.
        text_english="Tamil Nadu is located in South India.",
        query_id="q001",
        is_selected=False,
        source_query=FAKE_TRANSCRIPT,
        source_answer="Chennai",
    ),
]
FAKE_ANSWER = "சென்னை தமிழ் நாட்டின் தலைநகரமாகும்."  # Chennai is the capital of Tamil Nadu.

# NLI model mock — returns high entailment score.
_FAKE_NLI_SCORES = np.array([[0.05, 0.90, 0.05], [0.05, 0.75, 0.20]], dtype=np.float32)


@pytest.fixture(autouse=True)
def patch_all_externals():
    """Patch all external calls for the entire test module."""
    mock_nli = MagicMock()
    mock_nli.predict.return_value = _FAKE_NLI_SCORES

    patches = [
        # STT
        patch(
            "app.stt.transcribe_audio_with_retry",
            new=AsyncMock(return_value=(FAKE_TRANSCRIPT, 310.0)),
        ),
        # Embedder
        patch("app.embedder.encode_query", return_value=(FAKE_VECTOR, 42.0)),
        patch("app.embedder._model", MagicMock()),  # makes is_loaded() → True
        patch("app.embedder.load_model"),
        # Retriever
        patch("app.retriever.search", return_value=(FAKE_PASSAGES, 11.0)),
        patch("app.retriever.is_ready", return_value=True),
        patch(
            "app.retriever.collection_info",
            return_value={"status": "green", "point_count": 5000},
        ),
        patch("app.retriever.init_client"),
        # Generator
        patch("app.generator.generate_answer", return_value=(FAKE_ANSWER, 850.0)),
        patch("app.generator.init_client"),
        # NLI model (guardrails)
        patch("app.guardrails._nli_model", mock_nli),
        patch("app.guardrails.load_nli_model"),
    ]

    started = [p.start() for p in patches]
    yield
    for p in patches:
        p.stop()


@pytest_asyncio.fixture()
async def client():
    """Async httpx client backed by the FastAPI ASGI app."""
    from app.main import app  # import after patches are applied

    async with AsyncClient(
        transport=ASGITransport(app=app), base_url="http://test"
    ) as c:
        yield c


# ─────────────────────────────────────────────────────────────────────────────
# Health endpoint
# ─────────────────────────────────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_health_ok(client: AsyncClient):
    resp = await client.get("/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["qdrant_ok"] is True
    assert body["models_loaded"] is True
    assert body["status"] in ("ok", "degraded")


# ─────────────────────────────────────────────────────────────────────────────
# POST /query — audio mode
# ─────────────────────────────────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_query_audio_happy_path(client: AsyncClient):
    """End-to-end happy path: valid audio → answer returned, not refused."""
    # Minimal fake WAV header so the size check passes.
    fake_wav = b"RIFF" + b"\x00" * 100

    resp = await client.post(
        "/query",
        files={"file": ("test.wav", fake_wav, "audio/wav")},
    )
    assert resp.status_code == 200
    body = resp.json()

    assert body["refused"] is False
    assert body["answer"] == FAKE_ANSWER
    assert len(body["passages"]) == 2
    assert body["passages"][0]["score"] == pytest.approx(0.88, abs=1e-3)
    assert body["passages"][0]["is_selected"] is True

    timings = body["timings"]
    assert timings["ms_stt"] == pytest.approx(310.0, abs=1.0)
    assert timings["ms_embed"] == pytest.approx(42.0, abs=1.0)
    assert timings["ms_retrieve"] == pytest.approx(11.0, abs=1.0)
    assert timings["ms_generate"] == pytest.approx(850.0, abs=1.0)
    assert timings["ms_total"] > 0


@pytest.mark.asyncio
async def test_query_empty_file_rejected(client: AsyncClient):
    resp = await client.post(
        "/query",
        files={"file": ("empty.wav", b"", "audio/wav")},
    )
    assert resp.status_code == 400


@pytest.mark.asyncio
async def test_query_refused_on_low_relevance(client: AsyncClient):
    """Pipeline should refuse if top retrieval score is below threshold."""
    low_score_passages = [
        ScoredPassage(
            id=99,
            score=0.10,  # well below default threshold of 0.45
            text_tamil="Unrelated passage.",
            text_english="Unrelated passage.",
            query_id="qX",
            is_selected=False,
            source_query="",
            source_answer="",
        )
    ]
    with patch("app.retriever.search", return_value=(low_score_passages, 8.0)):
        resp = await client.post(
            "/query",
            files={"file": ("test.wav", b"RIFF" + b"\x00" * 100, "audio/wav")},
        )
    assert resp.status_code == 200
    body = resp.json()
    assert body["refused"] is True
    assert body["refusal_reason"] == "low_relevance"
    assert body["answer"] == ""


@pytest.mark.asyncio
async def test_query_refused_on_stt_failure(client: AsyncClient):
    """Pipeline should refuse if STT returns an empty transcript."""
    with patch(
        "app.stt.transcribe_audio_with_retry",
        new=AsyncMock(return_value=("", 200.0)),
    ):
        resp = await client.post(
            "/query",
            files={"file": ("test.wav", b"RIFF" + b"\x00" * 100, "audio/wav")},
        )
    assert resp.status_code == 200
    body = resp.json()
    assert body["refused"] is True
    assert body["refusal_reason"] == "stt_error"


@pytest.mark.asyncio
async def test_query_refused_on_low_groundedness(client: AsyncClient):
    """Pipeline should refuse if NLI entailment score is below threshold."""
    # Return very low entailment scores.
    mock_nli = MagicMock()
    mock_nli.predict.return_value = np.array(
        [[0.8, 0.05, 0.15], [0.7, 0.10, 0.20]], dtype=np.float32
    )
    with patch("app.guardrails._nli_model", mock_nli):
        resp = await client.post(
            "/query",
            files={"file": ("test.wav", b"RIFF" + b"\x00" * 100, "audio/wav")},
        )
    assert resp.status_code == 200
    body = resp.json()
    assert body["refused"] is True
    assert body["refusal_reason"] == "not_grounded"


# ─────────────────────────────────────────────────────────────────────────────
# POST /query/text — text mode (evaluation endpoint)
# ─────────────────────────────────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_query_text_happy_path(client: AsyncClient):
    resp = await client.post(
        "/query/text",
        json={"query": FAKE_TRANSCRIPT},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["refused"] is False
    assert body["answer"] == FAKE_ANSWER
    # ms_stt should be 0 in text mode.
    assert body["timings"]["ms_stt"] == 0.0


@pytest.mark.asyncio
async def test_query_text_empty_query_rejected(client: AsyncClient):
    resp = await client.post("/query/text", json={"query": ""})
    assert resp.status_code == 400


@pytest.mark.asyncio
async def test_response_schema_has_all_fields(client: AsyncClient):
    """Smoke test: response JSON contains all expected top-level fields."""
    resp = await client.post(
        "/query/text",
        json={"query": FAKE_TRANSCRIPT},
    )
    body = resp.json()
    for field in ("answer", "passages", "timings", "metadata", "refused", "refusal_reason"):
        assert field in body, f"Missing field: {field}"
    for timing_field in ("ms_stt", "ms_embed", "ms_retrieve", "ms_generate", "ms_groundedness", "ms_total"):
        assert timing_field in body["timings"], f"Missing timing: {timing_field}"
    for meta_field in ("top_score", "is_grounded", "query_tamil", "model_used"):
        assert meta_field in body["metadata"], f"Missing metadata: {meta_field}"
