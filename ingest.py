"""
ingest.py — One-shot script to index Tamil MS MARCO passages into Qdrant.

Dataset: ai4bharat/MSMARCO-XI, config="ta", split="train"
Fields used:
  - passages.Translated_passages  → Tamil text (indexed as vector + payload)
  - passages.English_passages     → English text (stored in payload only)
  - passages.is_selected          → ground truth relevance flag (payload only,
                                    NOT used to filter what gets indexed)
  - query_id, query, Answer       → stored in payload for eval

Usage:
  python ingest.py                 # index first 5 000 rows (default)
  python ingest.py --rows 20000    # index first 20 000 rows
  python ingest.py --rows 50000    # maximum recommended subset
  python ingest.py --reset         # drop + recreate collection before indexing

The script also writes eval_data.jsonl with (query_id, query_tamil, answer,
is_selected_indices) for use by eval.py.
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)


# ── Import app modules (loads .env via config.py) ──────────────────────────
from app.config import settings  # noqa: E402
from app import embedder  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Ingest Tamil MS MARCO into Qdrant")
    parser.add_argument(
        "--rows",
        type=int,
        default=5_000,
        help="Number of dataset rows to process (default: 5000, max recommended: 50000)",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=64,
        help="Embedding batch size (default: 64)",
    )
    parser.add_argument(
        "--reset",
        action="store_true",
        help="Drop and recreate the Qdrant collection before indexing",
    )
    parser.add_argument(
        "--eval-out",
        type=Path,
        default=Path("eval_data.jsonl"),
        help="Path to write eval metadata JSONL (default: eval_data.jsonl)",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    if args.rows > 50_000:
        logger.warning(
            "--rows=%d exceeds recommended maximum of 50 000. "
            "Embedding will be slow on CPU and may OOM.",
            args.rows,
        )

    # ── 1. Load dataset ─────────────────────────────────────────────────────
    logger.info("Loading ai4bharat/MSMARCO-XI (default, train), downloading Tamil partition via DuckDB …")
    try:
        import duckdb
    except ImportError:
        logger.error("duckdb library not installed. Run: pip install duckdb")
        sys.exit(1)

    # We use the local 0011 parquet file that was downloaded in the background
    # to completely bypass the Hugging Face PyArrow nested chunking bug and HTTP latency.
    conn = duckdb.connect()
    query = f"""
        SELECT * FROM read_parquet('0011_local.parquet')
        WHERE target_lang IN ('ta', 'tam_Taml')
        LIMIT {args.rows}
    """
    df = conn.execute(query).df()
    ds = df.to_dict('records')
    logger.info("Dataset loaded: %d rows.", len(ds))

    # ── 2. Load embedding model ─────────────────────────────────────────────
    embedder.load_model()

    # ── 3. Connect to Qdrant ────────────────────────────────────────────────
    from qdrant_client import QdrantClient  # noqa: PLC0415
    from qdrant_client.http import models as qm  # noqa: PLC0415

    client = QdrantClient(
        url=settings.qdrant_url,
        api_key=settings.qdrant_api_key,
        timeout=30,
    )

    collection_name = settings.collection_name

    if args.reset:
        logger.info("--reset: deleting collection '%s' if it exists …", collection_name)
        try:
            client.delete_collection(collection_name)
            logger.info("Collection deleted.")
        except Exception:
            logger.info("Collection did not exist, skipping delete.")

    # Create collection if it doesn't exist.
    existing = [c.name for c in client.get_collections().collections]
    if collection_name not in existing:
        logger.info(
            "Creating collection '%s' (dim=%d, COSINE) …",
            collection_name,
            settings.embedding_dim,
        )
        client.create_collection(
            collection_name=collection_name,
            vectors_config=qm.VectorParams(
                size=settings.embedding_dim,
                distance=qm.Distance.COSINE,
            ),
        )
    else:
        logger.info("Collection '%s' already exists — appending points.", collection_name)

    # ── 4. Build passage records ────────────────────────────────────────────
    logger.info("Extracting passages from %d rows …", len(ds))

    records: list[dict] = []  # {text_tamil, text_english, query_id, is_selected, query, answer}
    eval_records: list[dict] = []  # for eval_data.jsonl

    for row in ds:
        query_id = str(row.get("query_id", ""))
        query_tamil = row.get("query", "")
        answer = row.get("Answer", row.get("answer", ""))
        passages_obj = row.get("passages", {})

        tamil_texts = passages_obj.get("Translated_passages", [])
        english_texts = passages_obj.get("English_passages", [])
        is_selected_list = passages_obj.get("is_selected", [])

        # Pad shorter lists to the length of tamil_texts.
        n = len(tamil_texts)
        english_texts = list(english_texts) + [""] * max(0, n - len(english_texts))
        is_selected_list = list(is_selected_list) + [0] * max(0, n - len(is_selected_list))

        selected_indices = [i for i, v in enumerate(is_selected_list) if v == 1]

        for i, tamil_text in enumerate(tamil_texts):
            if not tamil_text:
                continue
            records.append(
                {
                    "text_tamil": tamil_text,
                    "text_english": english_texts[i] if i < len(english_texts) else "",
                    "query_id": query_id,
                    "is_selected": bool(is_selected_list[i]),
                    "query": query_tamil,
                    "answer": answer,
                }
            )

        eval_records.append(
            {
                "query_id": query_id,
                "query_tamil": query_tamil,
                "answer": answer,
                "selected_passage_indices": selected_indices,
                "total_passages": n,
            }
        )

    logger.info("Extracted %d passage records from %d queries.", len(records), len(eval_records))

    # ── 5. Embed in batches ─────────────────────────────────────────────────
    logger.info(
        "Embedding %d passages (batch_size=%d) — this may take several minutes on CPU …",
        len(records),
        args.batch_size,
    )
    texts = [r["text_tamil"] for r in records]
    t0 = time.perf_counter()
    vectors = embedder.encode_passages(texts, batch_size=args.batch_size)
    elapsed = time.perf_counter() - t0
    logger.info(
        "Embedding complete: %d vectors in %.1f s (%.0f passages/sec)",
        len(vectors),
        elapsed,
        len(vectors) / elapsed,
    )

    # ── 6. Upsert into Qdrant ───────────────────────────────────────────────
    from qdrant_client.http.models import PointStruct  # noqa: PLC0415

    UPSERT_BATCH = 256
    total_upserted = 0
    logger.info(
        "Upserting %d points into Qdrant (batch=%d) …", len(records), UPSERT_BATCH
    )

    # Use the current collection point count as ID offset so re-runs append.
    try:
        existing_count = client.get_collection(collection_name).points_count or 0
    except Exception:
        existing_count = 0

    for batch_start in range(0, len(records), UPSERT_BATCH):
        batch_records = records[batch_start : batch_start + UPSERT_BATCH]
        batch_vectors = vectors[batch_start : batch_start + UPSERT_BATCH]

        points = [
            PointStruct(
                id=existing_count + batch_start + i,
                vector=batch_vectors[i].tolist(),
                payload={
                    "passage_tamil": rec["text_tamil"],
                    "passage_english": rec["text_english"],
                    "query_id": rec["query_id"],
                    "is_selected": rec["is_selected"],
                    "query": rec["query"],
                    "answer": rec["answer"],
                },
            )
            for i, rec in enumerate(batch_records)
        ]
        client.upsert(collection_name=collection_name, points=points)
        total_upserted += len(points)
        logger.info(
            "  Upserted %d / %d points …", total_upserted, len(records)
        )

    logger.info(
        "✓ Indexed %d passages into Qdrant collection '%s'.",
        total_upserted,
        collection_name,
    )

    # ── 7. Write eval metadata ──────────────────────────────────────────────
    args.eval_out.parent.mkdir(parents=True, exist_ok=True)
    with args.eval_out.open("w", encoding="utf-8") as f:
        for rec in eval_records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    logger.info("✓ Eval metadata written to %s (%d queries).", args.eval_out, len(eval_records))

    # ── 8. Final summary ────────────────────────────────────────────────────
    info = client.get_collection(collection_name)
    logger.info(
        "Collection '%s': %d points total, status=%s",
        collection_name,
        info.points_count,
        info.status,
    )
    logger.info("Ingestion complete. Start the API: uvicorn app.main:app --reload")


if __name__ == "__main__":
    main()
