"""
scripts/eval_chunking.py — Day 5: Compare three chunking strategies.

For each strategy (fixed, semantic, metadata-aware) the script:
  1. Reads data/tamil_subset.parquet
  2. Chunks + embeds all passages → temporary Qdrant collection
  3. Runs every query in the parquet against it
  4. Computes Recall@3 and Recall@5 using is_selected ground truth
  5. Times the full index build

Prints a comparison table:
  Strategy | Chunks | Build time (s) | Recall@3 | Recall@5

Usage:
  # Make sure Qdrant is running: docker compose up -d
  # Make sure data/tamil_subset.parquet exists: python data/prepare_subset.py
  python scripts/eval_chunking.py
  python scripts/eval_chunking.py --parquet data/tamil_5k.parquet --top-k 5
"""
from __future__ import annotations

import argparse
import logging
import sys
import time
from pathlib import Path
from typing import Any

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Chunking strategy comparison")
    p.add_argument(
        "--parquet",
        type=Path,
        default=Path("data/tamil_subset.parquet"),
        help="Input parquet (from data/prepare_subset.py)",
    )
    p.add_argument("--top-k", type=int, default=5, help="Retrieve top-K (default 5)")
    p.add_argument("--qdrant-url", default="http://localhost:6333")
    p.add_argument(
        "--embed-batch",
        type=int,
        default=64,
        help="Embedding batch size (default 64)",
    )
    p.add_argument(
        "--max-chars",
        type=int,
        default=512,
        help="Max chunk size in characters (default 512)",
    )
    return p.parse_args()


# ── helpers ──────────────────────────────────────────────────────────────────

def recall_at_k(retrieved_indices: list[int], selected_indices: list[int], k: int) -> float:
    """Fraction of selected passages recovered in top-K retrieved chunks.

    retrieved_indices: passage_index values from top-K Qdrant hits
    selected_indices:  ground-truth relevant passage indices (is_selected==1)
    """
    if not selected_indices:
        return 1.0  # vacuously true
    top = set(retrieved_indices[:k])
    return len(top & set(selected_indices)) / len(selected_indices)


def build_collection(
    client: Any,
    collection_name: str,
    chunks: list[tuple[int, str]],     # (passage_index, text)
    embed_fn: Any,
    batch_size: int,
    embed_dim: int,
) -> float:
    """Embed and upsert all chunks. Returns build time in seconds."""
    from qdrant_client.http import models as qm
    from qdrant_client.http.models import PointStruct

    # Drop + recreate
    try:
        client.delete_collection(collection_name)
    except Exception:
        pass
    client.create_collection(
        collection_name=collection_name,
        vectors_config=qm.VectorParams(size=embed_dim, distance=qm.Distance.COSINE),
    )

    texts = [c[1] for c in chunks]
    passage_indices = [c[0] for c in chunks]

    t0 = time.perf_counter()
    vectors = embed_fn(texts, batch_size=batch_size)

    points = [
        PointStruct(
            id=i,
            vector=vectors[i].tolist(),
            payload={"passage_index": passage_indices[i]},
        )
        for i in range(len(chunks))
    ]
    # Upsert in batches
    UPSERT_BATCH = 256
    for start in range(0, len(points), UPSERT_BATCH):
        client.upsert(collection_name=collection_name, points=points[start: start + UPSERT_BATCH])

    return time.perf_counter() - t0


def eval_strategy(
    client: Any,
    collection_name: str,
    df: Any,
    embed_query_fn: Any,
    top_k: int,
) -> tuple[float, float]:
    """Run all queries and return (mean_recall@3, mean_recall@5)."""
    r3_scores: list[float] = []
    r5_scores: list[float] = []

    for _, row in df.iterrows():
        selected_indices = [i for i, v in enumerate(row["passages_selected"]) if v == 1]
        query = row["query"]
        if not query:
            continue

        query_vec, _ = embed_query_fn(query)
        hits = client.search(
            collection_name=collection_name,
            query_vector=query_vec,
            limit=top_k,
            with_payload=True,
        )
        retrieved_passage_indices = [h.payload["passage_index"] for h in hits]

        r3_scores.append(recall_at_k(retrieved_passage_indices, selected_indices, 3))
        r5_scores.append(recall_at_k(retrieved_passage_indices, selected_indices, top_k))

    mean_r3 = sum(r3_scores) / len(r3_scores) if r3_scores else 0.0
    mean_r5 = sum(r5_scores) / len(r5_scores) if r5_scores else 0.0
    return mean_r3, mean_r5


# ── main ─────────────────────────────────────────────────────────────────────

def main() -> None:
    args = parse_args()

    try:
        import pandas as pd
        from qdrant_client import QdrantClient
        from tabulate import tabulate
    except ImportError as e:
        raise SystemExit(f"Missing dependency: {e}")

    if not args.parquet.exists():
        log.error(
            "Parquet not found: %s — run: python data/prepare_subset.py", args.parquet
        )
        sys.exit(1)

    # Load parquet
    log.info("Loading %s …", args.parquet)
    df = pd.read_parquet(args.parquet)
    log.info("Loaded %d queries", len(df))

    # Load embedding model once
    log.info("Loading embedding model …")
    from app.embedder import encode_passages, encode_query, load_model
    load_model()
    from app.config import settings
    EMBED_DIM = settings.embedding_dim

    client = QdrantClient(url=args.qdrant_url, timeout=60)

    # Define strategies
    # Each strategy is a function: (passages: list[str], **kwargs) → list[(int, str)]
    from chunking.fixed import chunk_passages as fixed_chunk
    from chunking.semantic import chunk_passages as semantic_chunk
    from chunking.metadata_aware import chunk_passages as meta_chunk

    strategies = []
    for row in df.itertuples():
        pass  # just warm up iteration

    # Build per-strategy chunk lists across all rows
    def collect_chunks(chunk_fn, extra_kwargs=None) -> list[tuple[int, str]]:
        """Collect (global_passage_index, text) across all rows."""
        all_chunks: list[tuple[int, str]] = []
        global_offset = 0
        for _, row in df.iterrows():
            passages = list(row["passages_tamil"])
            if extra_kwargs:
                raw = chunk_fn(passages, **extra_kwargs)
            else:
                raw = chunk_fn(passages)
            # Remap passage_index to global space
            for (local_idx, text) in raw if isinstance(raw[0], tuple) if raw else []:
                all_chunks.append((global_offset + local_idx, text))
            global_offset += len(passages)
        return all_chunks

    def collect_chunks_meta() -> list[tuple[int, str]]:
        all_chunks: list[tuple[int, str]] = []
        global_offset = 0
        for _, row in df.iterrows():
            passages = list(row["passages_tamil"])
            raw = meta_chunk(
                passages,
                query_type=str(row.get("query_type", "unknown")),
                language="ta",
                max_chars=args.max_chars,
            )
            for mc in raw:
                all_chunks.append((global_offset + mc.passage_index, mc.chunk_text))
            global_offset += len(passages)
        return all_chunks

    def collect_fixed() -> list[tuple[int, str]]:
        all_chunks: list[tuple[int, str]] = []
        global_offset = 0
        for _, row in df.iterrows():
            passages = list(row["passages_tamil"])
            raw = fixed_chunk(passages, max_chars=args.max_chars)
            for (local_idx, text) in raw:
                all_chunks.append((global_offset + local_idx, text))
            global_offset += len(passages)
        return all_chunks

    def collect_semantic() -> list[tuple[int, str]]:
        all_chunks: list[tuple[int, str]] = []
        global_offset = 0
        for _, row in df.iterrows():
            passages = list(row["passages_tamil"])
            raw = semantic_chunk(passages, max_chars=args.max_chars)
            for (local_idx, text) in raw:
                all_chunks.append((global_offset + local_idx, text))
            global_offset += len(passages)
        return all_chunks

    strategy_defs = [
        ("fixed",     collect_fixed),
        ("semantic",  collect_semantic),
        ("meta_aware", collect_chunks_meta),
    ]

    # Also remap selected_indices to global space for recall
    # Build a flat list of (global_passage_index, selected_flag) for eval
    global_selected: list[set[int]] = []  # per-query: set of global passage indices that are selected
    global_offset = 0
    for _, row in df.iterrows():
        passages = list(row["passages_tamil"])
        sel = [i + global_offset for i, v in enumerate(row["passages_selected"]) if v == 1]
        global_selected.append(set(sel))
        global_offset += len(passages)

    results_table = []

    for strategy_name, collect_fn in strategy_defs:
        log.info("─── Strategy: %s ───", strategy_name)
        collection_name = f"chunking_eval_{strategy_name}"

        log.info("  Collecting chunks …")
        chunks = collect_fn()
        log.info("  %d chunks collected", len(chunks))

        log.info("  Building Qdrant collection …")
        build_time = build_collection(
            client=client,
            collection_name=collection_name,
            chunks=chunks,
            embed_fn=encode_passages,
            batch_size=args.embed_batch,
            embed_dim=EMBED_DIM,
        )
        log.info("  Build done in %.1f s", build_time)

        # Eval
        log.info("  Running queries …")
        r3_list: list[float] = []
        r5_list: list[float] = []
        for qi, (_, row) in enumerate(df.iterrows()):
            query = row["query"]
            if not query:
                continue
            query_vec, _ = encode_query(query)
            hits = client.search(
                collection_name=collection_name,
                query_vector=query_vec,
                limit=max(args.top_k, 5),
                with_payload=True,
            )
            retrieved = [h.payload["passage_index"] for h in hits]
            sel = global_selected[qi]
            r3_list.append(recall_at_k(retrieved, list(sel), 3))
            r5_list.append(recall_at_k(retrieved, list(sel), args.top_k))

        mean_r3 = sum(r3_list) / len(r3_list) if r3_list else 0.0
        mean_r5 = sum(r5_list) / len(r5_list) if r5_list else 0.0
        log.info("  Recall@3=%.4f  Recall@%d=%.4f", mean_r3, args.top_k, mean_r5)

        results_table.append([
            strategy_name,
            len(chunks),
            f"{build_time:.1f}",
            f"{mean_r3:.4f}",
            f"{mean_r5:.4f}",
        ])

    print("\n" + "=" * 62)
    print("  Chunking Strategy Comparison")
    print("=" * 62)
    print(tabulate(
        results_table,
        headers=["Strategy", "Chunks", "Build (s)", "Recall@3", f"Recall@{args.top_k}"],
        tablefmt="rounded_outline",
    ))
    print(f"\n  Dataset: {args.parquet}  |  Queries: {len(df)}  |  max_chars={args.max_chars}\n")


if __name__ == "__main__":
    main()
