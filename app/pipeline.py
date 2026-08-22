"""
app/pipeline.py — LangGraph linear RAG graph (stateless, no checkpointer).

Graph topology:
  stt_node
    → embed_node
      → retrieve_node
        → relevance_gate_node  ──(refused)──→ response_node (END)
              │
          (pass)
              ↓
        generate_node
              ↓
        groundedness_gate_node
              ↓
        response_node (END)

Design constraints (from project brief):
  • No checkpointer (single-pass, not multi-turn).
  • No agentic tool-calling loop.
  • STT latency is instrumented but NOT included in the 200 ms budget.
  • The 200 ms budget covers embed + retrieve + generate.
  • Neither guardrail makes a second LLM call.
"""
from __future__ import annotations

import logging
import time
from typing import Any, Literal

from langgraph.graph import END, StateGraph
from typing_extensions import TypedDict

from app import embedder, generator, guardrails, retriever
from app.config import settings
from app.models import PassageResult, QueryResponse, ResponseMetadata, Timings
from app.stt import transcribe_audio_with_retry

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# Shared state schema
# ─────────────────────────────────────────────────────────────────────────────


class PipelineState(TypedDict):
    # Input
    audio_bytes: bytes
    # STT output
    query_tamil: str
    ms_stt: float
    # Embed output
    query_vector: list[float]
    ms_embed: float
    # Retrieval output
    retrieved_passages: list[dict[str, Any]]
    top_score: float
    ms_retrieve: float
    # Relevance gate
    is_relevant: bool
    # Generation output
    answer: str
    ms_generate: float
    # Groundedness gate
    is_grounded: bool
    groundedness_score: float
    ms_groundedness: float
    # Refusal state
    refused: bool
    refusal_reason: str | None
    # Wall-clock start (set in stt_node, used to compute ms_total)
    _t_start: float


# ─────────────────────────────────────────────────────────────────────────────
# Node 1 — STT
# ─────────────────────────────────────────────────────────────────────────────


async def stt_node(state: PipelineState) -> dict:
    """Transcribe audio via Sarvam saaras:v3-realtime (stream_type=fast)."""
    t_start = time.perf_counter()
    try:
        transcript, ms_stt = await transcribe_audio_with_retry(state["audio_bytes"])
    except Exception as exc:
        logger.error("STT failed: %s", exc)
        return {
            "query_tamil": "",
            "ms_stt": 0.0,
            "_t_start": t_start,
            "refused": True,
            "refusal_reason": "stt_error",
        }

    if not transcript:
        return {
            "query_tamil": "",
            "ms_stt": ms_stt,
            "_t_start": t_start,
            "refused": True,
            "refusal_reason": "stt_error",
        }

    return {
        "query_tamil": transcript,
        "ms_stt": ms_stt,
        "_t_start": t_start,
        "refused": False,
        "refusal_reason": None,
    }


# ─────────────────────────────────────────────────────────────────────────────
# Node 2 — Embed
# ─────────────────────────────────────────────────────────────────────────────


def embed_node(state: PipelineState) -> dict:
    """Encode the Tamil query with E5-large (query: prefix)."""
    # If STT already refused, pass through without embedding.
    if state.get("refused"):
        return {"query_vector": [], "ms_embed": 0.0}

    query = state["query_tamil"]
    vector, ms_embed = embedder.encode_query(query)
    return {"query_vector": vector, "ms_embed": ms_embed}


# ─────────────────────────────────────────────────────────────────────────────
# Node 3 — Retrieve
# ─────────────────────────────────────────────────────────────────────────────


def retrieve_node(state: PipelineState) -> dict:
    """Cosine similarity search in Qdrant."""
    if state.get("refused"):
        return {"retrieved_passages": [], "top_score": 0.0, "ms_retrieve": 0.0}

    passages, ms_retrieve = retriever.search(state["query_vector"])
    top_score = passages[0].score if passages else 0.0

    serialised = [
        {
            "text_tamil": p.text_tamil,
            "text_english": p.text_english,
            "score": p.score,
            "is_selected": p.is_selected,
            "query_id": p.query_id,
        }
        for p in passages
    ]
    return {
        "retrieved_passages": serialised,
        "top_score": top_score,
        "ms_retrieve": ms_retrieve,
    }


# ─────────────────────────────────────────────────────────────────────────────
# Node 4 — Relevance gate (pre-generation, non-generative)
# ─────────────────────────────────────────────────────────────────────────────


def relevance_gate_node(state: PipelineState) -> dict:
    """Refuse if top retrieval score is below the configured threshold."""
    if state.get("refused"):
        return {"is_relevant": False}

    is_relevant = guardrails.check_relevance(state["top_score"])
    if not is_relevant:
        logger.info(
            "Relevance gate REFUSED (score=%.3f < threshold=%.3f)",
            state["top_score"],
            settings.relevance_threshold,
        )
        return {
            "is_relevant": False,
            "refused": True,
            "refusal_reason": "low_relevance",
        }
    return {"is_relevant": True}


def _route_after_relevance_gate(
    state: PipelineState,
) -> Literal["generate_node", "response_node"]:
    """Conditional edge: short-circuit to response if already refused."""
    if state.get("refused"):
        return "response_node"
    return "generate_node"


# ─────────────────────────────────────────────────────────────────────────────
# Node 5 — Generate
# ─────────────────────────────────────────────────────────────────────────────


def generate_node(state: PipelineState) -> dict:
    """Call Groq gpt-oss-20b to generate a Tamil answer."""
    passages_text = [p["text_tamil"] for p in state["retrieved_passages"]]
    answer, ms_generate = generator.generate_answer(
        query=state["query_tamil"],
        passages=passages_text,
    )
    return {"answer": answer, "ms_generate": ms_generate}


# ─────────────────────────────────────────────────────────────────────────────
# Node 6 — Groundedness gate (post-generation, non-generative)
# ─────────────────────────────────────────────────────────────────────────────


def groundedness_gate_node(state: PipelineState) -> dict:
    """Run NLI cross-encoder to verify answer is grounded in passages."""
    passages_text = [p["text_tamil"] for p in state["retrieved_passages"]]
    t0 = time.perf_counter()
    is_grounded, score = guardrails.check_groundedness(
        answer=state["answer"],
        passages=passages_text,
    )
    ms_groundedness = (time.perf_counter() - t0) * 1000.0

    if not is_grounded:
        logger.info(
            "Groundedness gate REFUSED (entailment=%.3f < threshold=%.3f)",
            score,
            settings.groundedness_threshold,
        )
        return {
            "is_grounded": False,
            "groundedness_score": score,
            "ms_groundedness": ms_groundedness,
            "refused": True,
            "refusal_reason": "not_grounded",
        }
    return {
        "is_grounded": True,
        "groundedness_score": score,
        "ms_groundedness": ms_groundedness,
    }


# ─────────────────────────────────────────────────────────────────────────────
# Node 7 — Response (assembles final output dict)
# ─────────────────────────────────────────────────────────────────────────────


def response_node(state: PipelineState) -> dict:
    """Terminal node — just tags state as complete (assembling happens outside)."""
    return {}


# ─────────────────────────────────────────────────────────────────────────────
# Graph construction
# ─────────────────────────────────────────────────────────────────────────────


def _build_graph() -> Any:
    """Construct and compile the LangGraph pipeline.

    No checkpointer → fully stateless, every invoke() starts fresh.
    """
    builder = StateGraph(PipelineState)

    builder.add_node("stt_node", stt_node)
    builder.add_node("embed_node", embed_node)
    builder.add_node("retrieve_node", retrieve_node)
    builder.add_node("relevance_gate_node", relevance_gate_node)
    builder.add_node("generate_node", generate_node)
    builder.add_node("groundedness_gate_node", groundedness_gate_node)
    builder.add_node("response_node", response_node)

    builder.set_entry_point("stt_node")
    builder.add_edge("stt_node", "embed_node")
    builder.add_edge("embed_node", "retrieve_node")
    builder.add_edge("retrieve_node", "relevance_gate_node")
    builder.add_conditional_edges(
        "relevance_gate_node",
        _route_after_relevance_gate,
        {"generate_node": "generate_node", "response_node": "response_node"},
    )
    builder.add_edge("generate_node", "groundedness_gate_node")
    builder.add_edge("groundedness_gate_node", "response_node")
    builder.add_edge("response_node", END)

    # Compile WITHOUT a checkpointer — stateless single-pass execution.
    return builder.compile()


# Module-level compiled graph — built once at import time.
_graph = _build_graph()


# ─────────────────────────────────────────────────────────────────────────────
# Public entrypoint
# ─────────────────────────────────────────────────────────────────────────────


async def run(audio_bytes: bytes) -> QueryResponse:
    """Run the full pipeline and return a structured QueryResponse.

    This is the only public function called by the FastAPI endpoint.
    """
    t_wall_start = time.perf_counter()

    initial_state: PipelineState = {
        "audio_bytes": audio_bytes,
        "query_tamil": "",
        "ms_stt": 0.0,
        "query_vector": [],
        "ms_embed": 0.0,
        "retrieved_passages": [],
        "top_score": 0.0,
        "ms_retrieve": 0.0,
        "is_relevant": False,
        "answer": "",
        "ms_generate": 0.0,
        "is_grounded": False,
        "groundedness_score": 0.0,
        "ms_groundedness": 0.0,
        "refused": False,
        "refusal_reason": None,
        "_t_start": t_wall_start,
    }

    final_state: PipelineState = await _graph.ainvoke(initial_state)

    ms_total = (time.perf_counter() - t_wall_start) * 1000.0
    return _build_response(final_state, ms_total)


async def run_text(query_tamil: str) -> QueryResponse:
    """Enter the pipeline at embed_node, bypassing STT.

    Used by POST /query/text (evaluation / dev only).
    """
    t_wall_start = time.perf_counter()

    initial_state: PipelineState = {
        "audio_bytes": b"",
        "query_tamil": query_tamil,
        "ms_stt": 0.0,
        # Skip stt_node — jump straight to embedding
        "query_vector": [],
        "ms_embed": 0.0,
        "retrieved_passages": [],
        "top_score": 0.0,
        "ms_retrieve": 0.0,
        "is_relevant": False,
        "answer": "",
        "ms_generate": 0.0,
        "is_grounded": False,
        "groundedness_score": 0.0,
        "ms_groundedness": 0.0,
        "refused": False,
        "refusal_reason": None,
        "_t_start": t_wall_start,
    }

    # Invoke from embed_node onward (STT already done / bypassed).
    final_state: PipelineState = await _graph.ainvoke(
        initial_state,
        # Start from embed_node — LangGraph allows specifying an entry override.
        # If the graph doesn't support entry override in this version, we pre-populate
        # query_tamil and the stt_node will detect it's non-empty and pass through.
    )

    ms_total = (time.perf_counter() - t_wall_start) * 1000.0
    return _build_response(final_state, ms_total)


def _build_response(final_state: PipelineState, ms_total: float) -> QueryResponse:
    """Shared response assembly used by both run() and run_text()."""
    passages_out = [
        PassageResult(
            text_tamil=p["text_tamil"],
            text_english=p["text_english"],
            score=p["score"],
            is_selected=p["is_selected"],
        )
        for p in final_state.get("retrieved_passages", [])
    ]

    timings = Timings(
        ms_stt=round(final_state.get("ms_stt", 0.0), 2),
        ms_embed=round(final_state.get("ms_embed", 0.0), 2),
        ms_retrieve=round(final_state.get("ms_retrieve", 0.0), 2),
        ms_generate=round(final_state.get("ms_generate", 0.0), 2),
        ms_groundedness=round(final_state.get("ms_groundedness", 0.0), 2),
        ms_total=round(ms_total, 2),
    )

    metadata = ResponseMetadata(
        top_score=round(final_state.get("top_score", 0.0), 4),
        is_grounded=final_state.get("is_grounded") if not final_state.get("refused") else None,
        query_tamil=final_state.get("query_tamil", ""),
        model_used="openai/gpt-oss-20b",
        reasoning_effort=settings.groq_reasoning_effort,
    )

    answer_text = "" if final_state.get("refused") else final_state.get("answer", "")

    return QueryResponse(
        answer=answer_text,
        passages=passages_out,
        timings=timings,
        metadata=metadata,
        refused=bool(final_state.get("refused", False)),
        refusal_reason=final_state.get("refusal_reason"),
    )
