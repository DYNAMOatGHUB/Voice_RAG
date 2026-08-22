"""
data/prepare_subset.py — Day 2: Save Tamil MS MARCO subset to parquet.

Loads ai4bharat/MSMARCO-XI (Tamil split), takes the first N rows, and saves
only the fields needed for indexing and evaluation to data/tamil_subset.parquet.

Saved columns:
  query_id, query, query_type,
  passages_tamil   (list of str)
  passages_english (list of str)
  passages_selected (list of int, 0/1)
  answer

Usage:
  python data/prepare_subset.py              # default 5 000 rows
  python data/prepare_subset.py --n 20000
  python data/prepare_subset.py --n 5000 --out data/tamil_5k.parquet
"""
from __future__ import annotations

import argparse
import logging
from pathlib import Path

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Prepare Tamil MS MARCO parquet subset")
    p.add_argument("--n", type=int, default=5_000, help="Number of rows (default 5000)")
    p.add_argument(
        "--out",
        type=Path,
        default=Path("data/tamil_subset.parquet"),
        help="Output parquet path",
    )
    return p.parse_args()


def main() -> None:
    args = parse_args()

    try:
        import pandas as pd
        from datasets import load_dataset
    except ImportError as e:
        raise SystemExit(f"Missing dependency: {e}. Run: pip install datasets pandas pyarrow")

    log.info("Loading ai4bharat/MSMARCO-XI (default, train), downloading Tamil partition via DuckDB …")
    import duckdb
    
    # Ensure output directory exists
    args.out.parent.mkdir(parents=True, exist_ok=True)
    
    # Execute extraction from the locally downloaded file
    conn = duckdb.connect()
    query = f"""
    COPY (
        SELECT * FROM read_parquet('0011_local.parquet')
        WHERE target_lang IN ('ta', 'tam_Taml')
        LIMIT {args.n}
    ) TO '{str(args.out)}' (FORMAT 'parquet')
    """
    conn.execute(query)
    
    # Verify and log
    df = pd.read_parquet(args.out)
    log.info("Dataset loaded: %d rows", len(df))

    n_passages = df["passages_tamil"].apply(len).sum()
    n_relevant  = df["passages_selected"].apply(sum).sum()
    log.info(
        "✓ Saved %d queries | %d passages (%d relevant) → %s",
        len(df), n_passages, n_relevant, args.out,
    )
    log.info("Columns: %s", list(df.columns))


if __name__ == "__main__":
    main()
