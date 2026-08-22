"""
scripts/bench_latency.py — Day 6: Real end-to-end latency benchmark.

Runs N queries through the live API (POST /query/text) and records
per-stage latency for each.  Prints P50/P70/P100 per stage and writes
a CSV for further analysis.

Requirements:
  • API server running (uvicorn app.main:app --port 8000)
  • eval_data.jsonl present (python ingest.py)
  • Real API keys in .env (actual Groq calls are made)

Usage:
  python scripts/bench_latency.py                  # 50 queries, localhost
  python scripts/bench_latency.py --n 100          # 100 queries
  python scripts/bench_latency.py --url https://your-deployed-url.com --n 50
  python scripts/bench_latency.py --audio-dir eval_audio/  # full audio path
"""
from __future__ import annotations

import argparse
import csv
import json
import logging
import time
from pathlib import Path

import httpx
import numpy as np
from tabulate import tabulate

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger(__name__)

STAGES = ["ms_stt", "ms_embed", "ms_retrieve", "ms_generate", "ms_groundedness", "ms_total"]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="End-to-end latency benchmark")
    p.add_argument("--n", type=int, default=50, help="Number of queries to run (default 50)")
    p.add_argument("--url", default="http://localhost:8000", help="API base URL")
    p.add_argument(
        "--eval-data",
        type=Path,
        default=Path("eval_data.jsonl"),
        help="Query source (default: eval_data.jsonl from ingest.py)",
    )
    p.add_argument(
        "--audio-dir",
        type=Path,
        default=None,
        help="Directory of <query_id>.wav files for audio mode. "
             "If omitted, uses /query/text (text mode, no STT).",
    )
    p.add_argument(
        "--out",
        type=Path,
        default=Path("bench_results.csv"),
        help="CSV output path (default: bench_results.csv)",
    )
    p.add_argument(
        "--timeout",
        type=float,
        default=60.0,
        help="Per-request HTTP timeout in seconds (default 60)",
    )
    return p.parse_args()


def pct(values: list[float], p: int) -> float:
    return float(np.percentile(values, p)) if values else 0.0


def main() -> None:
    args = parse_args()

    if not args.eval_data.exists():
        raise SystemExit(f"eval_data.jsonl not found: {args.eval_data}. Run ingest.py first.")

    records = []
    with args.eval_data.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    records = records[: args.n]
    log.info("Loaded %d queries from %s", len(records), args.eval_data)

    if args.audio_dir:
        log.info("Mode: AUDIO  ← POST /query with WAV files from %s", args.audio_dir)
    else:
        log.info("Mode: TEXT   ← POST /query/text (STT skipped, ms_stt will be 0)")

    # Store per-query results
    rows: list[dict] = []
    stage_data: dict[str, list[float]] = {s: [] for s in STAGES}

    errors = 0
    refused = 0

    with httpx.Client(timeout=args.timeout) as http:
        for idx, rec in enumerate(records, 1):
            query_id = rec.get("query_id", str(idx))
            query_tamil = rec.get("query_tamil", "")

            t_wall = time.perf_counter()

            try:
                if args.audio_dir:
                    wav_path = args.audio_dir / f"{query_id}.wav"
                    if not wav_path.exists():
                        log.warning("WAV not found: %s — skipping", wav_path)
                        errors += 1
                        continue
                    with wav_path.open("rb") as f:
                        resp = http.post(
                            f"{args.url}/query",
                            files={"file": (wav_path.name, f, "audio/wav")},
                        )
                else:
                    resp = http.post(
                        f"{args.url}/query/text",
                        json={"query": query_tamil},
                    )
                resp.raise_for_status()
            except Exception as exc:
                log.warning("Request %d failed: %s", idx, exc)
                errors += 1
                continue

            body = resp.json()
            wall_ms = (time.perf_counter() - t_wall) * 1000.0

            timings = body.get("timings", {})
            row = {"query_id": query_id, "refused": body.get("refused", False), "wall_ms": wall_ms}
            for stage in STAGES:
                val = float(timings.get(stage, 0.0))
                row[stage] = val
                stage_data[stage].append(val)

            rows.append(row)
            if body.get("refused"):
                refused += 1

            if idx % 10 == 0:
                log.info(
                    "  %d/%d done | errors=%d | refused=%d | last ms_total=%.0f",
                    idx, len(records), errors, refused, row.get("ms_total", 0),
                )

    n_ok = len(rows)
    log.info("Benchmark complete: %d ok | %d errors | %d refused", n_ok, errors, refused)

    # ── Write CSV ─────────────────────────────────────────────────────────────
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="", encoding="utf-8") as csvf:
        fieldnames = ["query_id", "refused", "wall_ms"] + STAGES
        writer = csv.DictWriter(csvf, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    log.info("CSV written: %s", args.out)

    # ── Print table ───────────────────────────────────────────────────────────
    table = []
    for stage in STAGES:
        vals = stage_data[stage]
        if not vals:
            table.append([stage, "—", "—", "—", 0])
        else:
            table.append([stage, f"{pct(vals,50):.1f}", f"{pct(vals,70):.1f}", f"{pct(vals,100):.1f}", len(vals)])

    print(f"\n{'='*60}")
    print(f"  Latency Benchmark — {n_ok} queries @ {args.url}")
    mode = "audio" if args.audio_dir else "text (no STT)"
    print(f"  Mode: {mode}  |  errors: {errors}  |  refused: {refused}")
    print(f"{'='*60}")
    print(tabulate(
        table,
        headers=["Stage", "P50 ms", "P70 ms", "P100 ms", "N"],
        tablefmt="rounded_outline",
    ))
    print()

    # Flag if retrieval-to-output budget exceeded
    retrieve_generate = [
        stage_data["ms_embed"][i] + stage_data["ms_retrieve"][i] + stage_data["ms_generate"][i]
        for i in range(min(len(stage_data["ms_embed"]), len(stage_data["ms_retrieve"]), len(stage_data["ms_generate"])))
    ]
    if retrieve_generate:
        p50_budget = pct(retrieve_generate, 50)
        p100_budget = pct(retrieve_generate, 100)
        budget_flag = "✓ UNDER" if p50_budget < 200 else "✗ OVER"
        print(f"  200 ms budget (embed+retrieve+generate):")
        print(f"    P50  = {p50_budget:.1f} ms  {budget_flag} 200 ms")
        print(f"    P100 = {p100_budget:.1f} ms")
        print()


if __name__ == "__main__":
    main()
