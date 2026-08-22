"""
eval.py — Offline evaluation script for the Voice RAG pipeline.

Reads eval_data.jsonl (produced by ingest.py) and sends queries through
the live FastAPI server, computing:

  Retrieval quality:
    • Precision@K   — fraction of top-K retrieved passages that are is_selected
    • Recall@K      — fraction of is_selected passages retrieved in top-K
    • MRR           — Mean Reciprocal Rank of first is_selected hit

  Latency (P50 / P70 / P100 across all queries):
    • ms_stt, ms_embed, ms_retrieve, ms_generate, ms_groundedness, ms_total

Modes:
  --text-mode   Submit Tamil text strings directly (skips STT, fastest)
  (default)     Expects WAV files in --audio-dir

Usage:
  python eval.py --text-mode --limit 200
  python eval.py --audio-dir eval_audio/ --limit 100
  python eval.py --text-mode --limit 500 --out eval_results.json
"""
from __future__ import annotations

import argparse
import json
import logging
import time
from pathlib import Path
from typing import Any

import httpx
import numpy as np
from tabulate import tabulate

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)

DEFAULT_API_URL = "http://localhost:8000"
TEXT_MODE_ENDPOINT = "/query/text"   # see note below


# ─────────────────────────────────────────────────────────────────────────────
# NOTE: text-mode endpoint
# eval.py uses a thin /query/text endpoint that accepts a JSON body
#   { "query": "<Tamil text>" }
# and runs the pipeline from the embed_node onward (skipping STT).
# This endpoint is defined directly in main.py (see below) as a convenience
# for evaluation purposes only — it is NOT part of the production API surface.
# ─────────────────────────────────────────────────────────────────────────────


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Evaluate Voice RAG pipeline")
    p.add_argument(
        "--eval-data",
        type=Path,
        default=Path("eval_data.jsonl"),
        help="Path to eval_data.jsonl produced by ingest.py",
    )
    p.add_argument(
        "--limit",
        type=int,
        default=200,
        help="Number of queries to evaluate (default: 200)",
    )
    p.add_argument(
        "--text-mode",
        action="store_true",
        help="Submit Tamil text directly (skip STT). Requires /query/text endpoint.",
    )
    p.add_argument(
        "--audio-dir",
        type=Path,
        default=Path("eval_audio"),
        help="Directory containing WAV files named <query_id>.wav (for audio mode)",
    )
    p.add_argument(
        "--api-url",
        default=DEFAULT_API_URL,
        help=f"Base URL of the FastAPI server (default: {DEFAULT_API_URL})",
    )
    p.add_argument(
        "--top-k",
        type=int,
        default=5,
        help="K for precision/recall computation (should match server TOP_K setting)",
    )
    p.add_argument(
        "--timeout",
        type=float,
        default=30.0,
        help="HTTP request timeout in seconds (default: 30)",
    )
    p.add_argument(
        "--out",
        type=Path,
        default=Path("eval_results.json"),
        help="Path to write JSON results (default: eval_results.json)",
    )
    return p.parse_args()


# ─────────────────────────────────────────────────────────────────────────────
# Metric helpers
# ─────────────────────────────────────────────────────────────────────────────


def precision_at_k(retrieved_is_selected: list[bool], k: int) -> float:
    top = retrieved_is_selected[:k]
    return sum(top) / k if k > 0 else 0.0


def recall_at_k(
    retrieved_is_selected: list[bool],
    total_relevant: int,
    k: int,
) -> float:
    if total_relevant == 0:
        return 1.0  # vacuously true
    top = retrieved_is_selected[:k]
    return sum(top) / total_relevant


def reciprocal_rank(retrieved_is_selected: list[bool]) -> float:
    for i, flag in enumerate(retrieved_is_selected):
        if flag:
            return 1.0 / (i + 1)
    return 0.0


def percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    return float(np.percentile(values, pct))


# ─────────────────────────────────────────────────────────────────────────────
# API interaction
# ─────────────────────────────────────────────────────────────────────────────


def call_text_mode(
    client: httpx.Client,
    api_url: str,
    query_tamil: str,
    timeout: float,
) -> dict[str, Any] | None:
    """POST to /query/text with JSON body."""
    try:
        resp = client.post(
            f"{api_url}{TEXT_MODE_ENDPOINT}",
            json={"query": query_tamil},
            timeout=timeout,
        )
        resp.raise_for_status()
        return resp.json()
    except httpx.HTTPStatusError as exc:
        logger.warning("HTTP %d for query '%s…': %s", exc.response.status_code, query_tamil[:30], exc)
    except Exception as exc:
        logger.warning("Request failed: %s", exc)
    return None


def call_audio_mode(
    client: httpx.Client,
    api_url: str,
    audio_path: Path,
    timeout: float,
) -> dict[str, Any] | None:
    """POST to /query with a WAV file."""
    try:
        with audio_path.open("rb") as f:
            resp = client.post(
                f"{api_url}/query",
                files={"file": (audio_path.name, f, "audio/wav")},
                timeout=timeout,
            )
        resp.raise_for_status()
        return resp.json()
    except httpx.HTTPStatusError as exc:
        logger.warning("HTTP %d for %s: %s", exc.response.status_code, audio_path.name, exc)
    except Exception as exc:
        logger.warning("Request failed for %s: %s", audio_path.name, exc)
    return None


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────


def main() -> None:
    args = parse_args()

    if not args.eval_data.exists():
        logger.error(
            "eval_data.jsonl not found at %s. Run ingest.py first.", args.eval_data
        )
        raise SystemExit(1)

    # Load eval records.
    records: list[dict] = []
    with args.eval_data.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    records = records[: args.limit]
    logger.info("Evaluating %d queries …", len(records))

    # Latency buckets.
    lat: dict[str, list[float]] = {
        "ms_stt": [],
        "ms_embed": [],
        "ms_retrieve": [],
        "ms_generate": [],
        "ms_groundedness": [],
        "ms_total": [],
    }

    precision_scores: list[float] = []
    recall_scores: list[float] = []
    rr_scores: list[float] = []
    refused_count = 0
    error_count = 0

    with httpx.Client() as http_client:
        for idx, rec in enumerate(records, 1):
            query_id = rec["query_id"]
            query_tamil = rec["query_tamil"]
            total_relevant = len(rec.get("selected_passage_indices", []))

            if args.text_mode:
                result = call_text_mode(
                    http_client, args.api_url, query_tamil, args.timeout
                )
            else:
                audio_path = args.audio_dir / f"{query_id}.wav"
                if not audio_path.exists():
                    logger.warning("WAV not found: %s — skipping", audio_path)
                    error_count += 1
                    continue
                result = call_audio_mode(http_client, args.api_url, audio_path, args.timeout)

            if result is None:
                error_count += 1
                continue

            # ── Accumulate latency ────────────────────────────────────────
            timings = result.get("timings", {})
            for key in lat:
                val = timings.get(key)
                if val is not None:
                    lat[key].append(float(val))

            # ── Accumulate retrieval metrics ──────────────────────────────
            if result.get("refused"):
                refused_count += 1
                # Refused queries count as zero precision/recall/RR.
                precision_scores.append(0.0)
                recall_scores.append(0.0)
                rr_scores.append(0.0)
            else:
                passages = result.get("passages", [])
                retrieved_flags = [p.get("is_selected", False) for p in passages]
                precision_scores.append(precision_at_k(retrieved_flags, args.top_k))
                recall_scores.append(recall_at_k(retrieved_flags, total_relevant, args.top_k))
                rr_scores.append(reciprocal_rank(retrieved_flags))

            if idx % 25 == 0:
                logger.info(
                    "  Progress: %d/%d  errors=%d  refused=%d",
                    idx, len(records), error_count, refused_count,
                )

    # ─────────────────────────────────────────────────────────────────────────
    # Report
    # ─────────────────────────────────────────────────────────────────────────

    n_answered = len(records) - error_count

    latency_table = []
    for stage, values in lat.items():
        if not values:
            latency_table.append([stage, "—", "—", "—", 0])
            continue
        latency_table.append(
            [
                stage,
                f"{percentile(values, 50):.1f}",
                f"{percentile(values, 70):.1f}",
                f"{percentile(values, 100):.1f}",
                len(values),
            ]
        )

    print("\n" + "=" * 60)
    print(f"  Voice RAG Evaluation — {n_answered} queries")
    print("=" * 60)
    print("\n── Latency (ms) ──────────────────────────────────────────")
    print(
        tabulate(
            latency_table,
            headers=["Stage", "P50", "P70", "P100", "N"],
            tablefmt="rounded_outline",
        )
    )

    print("\n── Retrieval Quality ─────────────────────────────────────")
    metrics_table = [
        ["Precision@K", f"{np.mean(precision_scores):.4f}" if precision_scores else "—"],
        ["Recall@K",    f"{np.mean(recall_scores):.4f}"    if recall_scores else "—"],
        ["MRR",         f"{np.mean(rr_scores):.4f}"        if rr_scores else "—"],
        ["Refused",     f"{refused_count} / {n_answered}"],
        ["Errors",      str(error_count)],
    ]
    print(tabulate(metrics_table, headers=["Metric", "Value"], tablefmt="rounded_outline"))
    print(f"  K = {args.top_k}\n")

    # ── Write JSON results ────────────────────────────────────────────────
    results_out = {
        "n_queries": len(records),
        "n_answered": n_answered,
        "refused": refused_count,
        "errors": error_count,
        "top_k": args.top_k,
        "retrieval": {
            "precision_at_k": float(np.mean(precision_scores)) if precision_scores else None,
            "recall_at_k": float(np.mean(recall_scores)) if recall_scores else None,
            "mrr": float(np.mean(rr_scores)) if rr_scores else None,
        },
        "latency_ms": {
            stage: {
                "p50": percentile(values, 50),
                "p70": percentile(values, 70),
                "p100": percentile(values, 100),
                "n": len(values),
            }
            for stage, values in lat.items()
        },
    }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as f:
        json.dump(results_out, f, indent=2, ensure_ascii=False)
    logger.info("Results written to %s", args.out)


if __name__ == "__main__":
    main()
